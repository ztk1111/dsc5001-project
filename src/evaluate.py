"""评估指标（proposal 第 5 节）。

RQ1 预测质量：Average Precision（主指标）、ROC-AUC、Brier score，
与常数基线（训练流行率）对照并报告 prevalence。

RQ2 特征价值：Set B 减 Set A 的成对差（AP / Brier），跨扩展折与 holdout 汇总。

RQ3 选择质量：每个 campaign 内按预测概率排序，取容量 ceil(cap×n) 的 top 集：
  - Precision@cap = 选中行中 7 天点击的比例；
  - 与同批收件人随机选择对照（期望 = 该 campaign 的点击率）；
  - Lift = Precision@cap / campaign 点击率（零点击 campaign 的 Lift 标记为 NaN）；
  - Coverage = 选中点击数 / 该 campaign 总点击数。
  并列分数按固定 message_id 升序规则打破（保证可复现）。
同时给出 campaign 层面未加权均值与按收件人加权的汇总。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config


def paired_selection_gaps(per_campaign: pd.DataFrame, starts: pd.Series,
                          contrasts: list[tuple[str, str]]) -> pd.DataFrame:
    """对配对的活动精度差，按固定 7 天连续日历块重采样。"""
    keys = ["campaign_type", "campaign_id"]
    wide = per_campaign.pivot(index=keys + ["capacity"], columns="model",
                              values="precision_at_k").reset_index()
    wide = wide.join(starts.rename("start"), on=keys).sort_values("start")
    if wide["start"].isna().any():
        raise ValueError("容量评估缺少 campaign 首发时间")
    wide["block"] = (wide["start"].dt.normalize() - pd.Timestamp("1970-01-05")).dt.days // 7
    rng = np.random.default_rng(config.RANDOM_SEED)
    rows = []
    for high, low in contrasts:
        for capacity, group in wide.groupby("capacity"):
            gap = group[high] - group[low]
            if gap.isna().any():
                raise ValueError(f"未配对的活动: {high} / {low}")
            blocks = gap.groupby(group["block"]).agg(["sum", "count"])
            if len(blocks) >= 2:
                picks = rng.integers(len(blocks), size=(4000, len(blocks)))
                means = (blocks["sum"].to_numpy()[picks].sum(axis=1)
                         / blocks["count"].to_numpy()[picks].sum(axis=1))
                lower, upper = np.quantile(means, [0.025, 0.975])
            else:
                lower, upper = np.nan, np.nan
            rows.append({
                "contrast": f"{high} − {low}", "capacity": capacity,
                "mean_gap": gap.mean(), "ci_low": lower, "ci_high": upper,
                "share_positive": (gap > 0).mean(), "n_campaigns": len(gap),
                "n_blocks": len(blocks),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# RQ1: 预测质量
# ---------------------------------------------------------------------------
def classification_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """AP（主）、ROC-AUC、Brier；退化情形（单一边际）返回 NaN 而非报错。"""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    out = {
        "n": int(len(y_true)),
        "prevalence": float(np.mean(y_true)),
    }
    out["ap"] = (float(average_precision_score(y_true, y_score))
                 if 0 < out["prevalence"] < 1 else float("nan"))
    out["roc_auc"] = (float(roc_auc_score(y_true, y_score))
                      if 0 < out["prevalence"] < 1 else float("nan"))
    out["brier"] = float(np.mean((y_score - y_true) ** 2))
    return out


# ---------------------------------------------------------------------------
# RQ3: 容量约束选择
# ---------------------------------------------------------------------------
def _top_k_mask(scores: pd.Series, ids: pd.Series, k: int) -> np.ndarray:
    """top-k 掩码：分数降序，并列按 message_id 升序（固定规则）。"""
    order = pd.DataFrame({"s": scores.values, "i": ids.values})
    order = order.sort_values(["s", "i"], ascending=[False, True], kind="mergesort")
    mask = np.zeros(len(scores), dtype=bool)
    mask[order.index.to_numpy()[:k]] = True
    return mask


def selection_metrics_per_campaign(df: pd.DataFrame, score_col: str,
                                   id_col: str = "message_id",
                                   label_col: str = "clicked_7d"
                                   ) -> pd.DataFrame:
    """逐 campaign × 容量 计算 Precision/Lift/Coverage 与随机对照。

    df 需含: campaign 分组键列、score_col、id_col、label_col。
    返回长表：campaign 键, capacity, n_campaign, k, n_clicks_campaign,
    precision_at_k, random_precision, lift, coverage。
    """
    key = ["campaign_type", "campaign_id"]
    rows = []
    for camp, g in df.groupby(key, sort=False, observed=True):
        n = len(g)
        y = g[label_col].to_numpy()
        total_clicks = int(y.sum())
        prevalence = total_clicks / n if n else np.nan
        for cap in config.CAPACITY_LEVELS:
            k = min(n, math.ceil(cap * n))  # 容量向上取整
            mask = _top_k_mask(g[score_col], g[id_col], k)
            sel_clicks = int(y[mask].sum())
            prec = sel_clicks / k if k else np.nan
            rows.append({
                **dict(zip(key, camp)),
                "capacity": cap, "n_campaign": n, "k": k,
                "n_clicks_campaign": total_clicks,
                "precision_at_k": prec,
                "random_precision": prevalence,   # 同批收件人随机选择的期望精度
                "lift": prec / prevalence if prevalence and prevalence > 0 else np.nan,
                "coverage": sel_clicks / total_clicks if total_clicks else np.nan,
            })
    return pd.DataFrame(rows)


def aggregate_selection(per_campaign: pd.DataFrame) -> pd.DataFrame:
    """campaign 未加权均值 + 收件人加权汇总。"""
    rows = []
    for cap, g in per_campaign.groupby("capacity"):
        weighted = (g["precision_at_k"] * g["k"]).sum() / g["k"].sum()
        weighted_random = (g["random_precision"] * g["k"]).sum() / g["k"].sum()
        selected_clicks = (g["precision_at_k"] * g["k"]).round().sum()
        total_clicks = g["n_clicks_campaign"].sum()
        rows.append({
            "capacity": cap,
            "n_campaigns": len(g),
            "precision_campaign_mean": g["precision_at_k"].mean(),
            "precision_recipient_weighted": weighted,
            "random_precision_weighted": weighted_random,
            "lift_campaign_mean": g["lift"].mean(),          # 零点击 campaign 的 NaN 被跳过
            "n_campaigns_lift_undefined": int(g["lift"].isna().sum()),
            "coverage_campaign_mean": g["coverage"].mean(),
            "n_selected": int(g["k"].sum()),
            "n_selected_clicks": int(selected_clicks),
            "coverage_pooled": selected_clicks / total_clicks if total_clicks else np.nan,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# RQ2: 成对差
# ---------------------------------------------------------------------------
def paired_differences(records: pd.DataFrame,
                       metric: str) -> pd.DataFrame:
    """Set B - Set A 的成对差。records 需含列: algorithm, feature_set, fold, metric 列。"""
    wide = records.pivot_table(index=["algorithm", "fold"], columns="feature_set",
                               values=metric, aggfunc="first")
    wide["diff_b_minus_a"] = wide.get("B") - wide.get("A")
    return wide.reset_index()

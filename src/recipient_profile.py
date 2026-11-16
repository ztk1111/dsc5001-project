"""收件人画像：容易点击邮件的收件人由哪些维度构成？

背景：campaign 画像已证明点击差异 98.8% 发生在收件人层面（campaign 仅 1.2%），
因此"什么人容易点"才是可回答的问题。本模块从两个互补角度刻画：

  1. 描述统计：点击者 vs 未点击者在各维度上的分布差异（标准化差 Cohen's d），
     以及按分位数分箱的点击率曲线（单调性 = 该维度的判别力）；
  2. 模型证据：在 holdout 上重拟合 HGB（Set B），用置换重要性
     （permutation importance, scoring=AP）量化模型实际依赖哪些维度。

维度清单（均为发送前可知，与主实验防泄漏口径一致）：
  - 接触频率: hist_emails_30d, hist_emails_total
  - 近因:     days_since_last_email
  - 参与强度: hist_open_count/rate, hist_click_count/rate
  - 历史有无: no_history_flag
  - 购买关系: has_purchased_before（发送时已首次购买）, purchase_tenure_days
    （来自 client_first_purchase_date.csv，仅用于本画像，不进入冻结模型）

输出：
  reports/recipient_profile.md             分析报告
  reports/figures/recipient_curves.png     关键维度的分箱点击率曲线
  reports/figures/recipient_importance.png 置换重要性条形图

用法: python -m src.recipient_profile [--perm-sample 40000]
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src import config
from src.features import build_features
from src.models import build_model
from src.run_experiments import load_inputs
from src.split import make_temporal_splits

FIG_DIR = config.REPORT_DIR / "figures"

DIMS = [
    ("hist_emails_30d", "近30天邮件数"),
    ("hist_emails_total", "历史邮件总数"),
    ("days_since_last_email", "距上封邮件(天)"),
    ("hist_open_count", "历史打开次数"),
    ("hist_open_rate", "历史打开率"),
    ("hist_click_count", "历史点击次数"),
    ("hist_click_rate", "历史点击率"),
    ("no_history_flag", "无历史标记(0/1)"),
    ("has_purchased_before", "发送时已购买(0/1)"),
    ("purchase_tenure_days", "购买时长(天)"),
]

CURVE_DIMS = ["hist_click_rate", "hist_open_rate", "days_since_last_email",
              "hist_emails_30d", "hist_open_count", "purchase_tenure_days"]


def add_purchase_dimensions(sample: pd.DataFrame) -> pd.DataFrame:
    """并入 client_first_purchase_date，构造发送时点的购买关系维度。"""
    fp_path = config.RAW_DIR / config.FIRST_PURCHASE_FILENAME
    out = sample.copy()
    if not fp_path.exists():
        out["has_purchased_before"] = np.nan
        out["purchase_tenure_days"] = np.nan
        return out
    fp = pd.read_csv(fp_path)
    fp["first_purchase_date"] = pd.to_datetime(fp["first_purchase_date"],
                                               errors="coerce")
    out = out.merge(fp, on="client_id", how="left")
    before = out["first_purchase_date"] <= out["sent_at"]
    out["has_purchased_before"] = before.fillna(False).astype("float64")
    out["purchase_tenure_days"] = np.where(
        before, (out["sent_at"] - out["first_purchase_date"]).dt.total_seconds()
        / 86400.0, np.nan)
    return out.drop(columns=["first_purchase_date"])


def profile_table(df: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """点击者 vs 未点击者的维度对比 + Cohen's d。"""
    rows = []
    pos, neg = df.loc[y == 1], df.loc[y == 0]
    for col, label in DIMS:
        a, b = pos[col].dropna(), neg[col].dropna()
        if len(a) == 0 or len(b) == 0:
            continue
        pooled = np.sqrt((a.var() + b.var()) / 2)
        rows.append({
            "dimension": f"{label} ({col})",
            "clickers_mean": a.mean(), "clickers_median": a.median(),
            "nonclickers_mean": b.mean(), "nonclickers_median": b.median(),
            "cohens_d": (a.mean() - b.mean()) / pooled if pooled else np.nan,
        })
    return pd.DataFrame(rows)


def binned_curves(df: pd.DataFrame, y: pd.Series) -> dict[str, pd.DataFrame]:
    """每个关键维度按十分位分箱的点击率。"""
    out = {}
    for col in CURVE_DIMS:
        s = df[col]
        valid = s.notna() & (s >= 0)
        if valid.sum() < 1000:
            continue
        q = pd.qcut(s[valid], 10, duplicates="drop")
        g = y[valid].groupby(q, observed=True).agg(["mean", "size"])
        out[col] = g.rename(columns={"mean": "click_rate", "size": "n"})
    return out


def model_importance(X: pd.DataFrame, y: pd.Series, splits: dict,
                     perm_sample: int) -> pd.DataFrame:
    """在 holdout 上重拟合 HGB-SetB，计算置换重要性（scoring=AP）。"""
    hold = splits["holdout"]
    pipe = build_model("hgb", 0.05, X.iloc[hold.train])
    pipe.fit(X.iloc[hold.train], y.iloc[hold.train])

    rng = np.random.default_rng(config.RANDOM_SEED)
    va_pos = rng.choice(hold.valid, size=min(perm_sample, len(hold.valid)),
                        replace=False)
    X_va, y_va = X.iloc[va_pos], y.iloc[va_pos].to_numpy()
    r = permutation_importance(pipe, X_va, y_va, scoring="average_precision",
                               n_repeats=3, random_state=config.RANDOM_SEED,
                               n_jobs=-1)
    return (pd.DataFrame({"dimension": X.columns,
                          "importance_drop_ap": r.importances_mean,
                          "std": r.importances_std})
            .sort_values("importance_drop_ap", ascending=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--perm-sample", type=int, default=40000)
    args = parser.parse_args()

    sample, events = load_inputs(None)
    print("[load] 并入购买关系维度 ...")
    sample = add_purchase_dimensions(sample)

    Xa, Xb, feat_meta = build_features(sample, events)
    y = sample["clicked_7d"].reset_index(drop=True)

    hist_cols = [c for c, _ in DIMS if c in Xb.columns]
    purch_cols = [c for c in ("has_purchased_before", "purchase_tenure_days")
                  if c in sample.columns]
    df = pd.concat([Xb[hist_cols].reset_index(drop=True),
                    sample[purch_cols].reset_index(drop=True)],
                   axis=1)

    tbl = profile_table(df, y)
    print("[profile] 维度对比（按 Cohen's d 绝对值排序的前 5）:")
    print(tbl.reindex(tbl["cohens_d"].abs().sort_values(ascending=False).index)
          .head(5).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    curves = binned_curves(df, y)

    print("[model] 重拟合 HGB-SetB 并计算置换重要性 ...")
    eligible, splits = make_temporal_splits(sample)
    pos = eligible["_sample_pos"].to_numpy()
    X_sets = {"B": Xb.iloc[pos].reset_index(drop=True)}
    y_elig = eligible["clicked_7d"].reset_index(drop=True)
    imp = model_importance(X_sets["B"], y_elig, splits, args.perm_sample)
    print("[model] 置换重要性前 8:")
    print(imp.head(8).to_string(index=False,
                                float_format=lambda x: f"{x:.5f}"))

    # ---- 图 1: 分箱点击率曲线 ----
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, (col, g) in zip(axes.ravel(), curves.items()):
        labels = [f"{i.mid:.4g}" if hasattr(i, "mid") else str(i)
                  for i in g.index]
        ax.bar(range(len(g)), g["click_rate"], color="#4C72B0", width=0.7)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_title(col, fontsize=10)
        ax.set_ylabel("click rate")
        ax.axhline(y.mean(), color="#C44E52", ls="--", lw=1)
    fig.suptitle("Click rate by decile of each recipient dimension "
                 "(red dashed = overall rate)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "recipient_curves.png", dpi=150)
    plt.close(fig)

    # ---- 图 2: 置换重要性 ----
    top = imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh(top["dimension"], top["importance_drop_ap"],
            xerr=top["std"], color="#55A868")
    ax.set_xlabel("AP drop when permuted (holdout, HGB + Set B)")
    ax.set_title("Permutation importance of recipient dimensions")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "recipient_importance.png", dpi=150)
    plt.close(fig)

    # ---- 报告 ----
    tbl_sorted = tbl.reindex(
        tbl["cohens_d"].abs().sort_values(ascending=False).index)
    lines = [
        "# 收件人画像：容易点击邮件的人由哪些维度构成？",
        f"生成时间: {pd.Timestamp.now():%Y-%m-%d %H:%M}；样本 {len(sample):,} 行"
        "（含购买关系维度）\n",
        "维度体系：接触频率 / 近因 / 参与强度 / 历史有无 / 购买关系，"
        "全部为发送前可知信息。\n",
        "## 1. 点击者 vs 未点击者（按标准化差排序）\n",
        tbl_sorted.to_markdown(index=False, floatfmt=".4f"),
        "\n## 2. 分位数分箱的点击率（单调性即判别力）\n",
    ]
    for col, g in curves.items():
        lo, hi = g.index[0], g.index[-1]
        lines.append(f"- **{col}**: 最低十分位 {g['click_rate'].iloc[0]:.2%} → "
                     f"最高十分位 {g['click_rate'].iloc[-1]:.2%}"
                     f"（区间 [{lo}, {hi}]，每箱约 {int(g['n'].mean()):,} 行）")
    lines += [
        "\n## 3. 模型实际依赖哪些维度（holdout 置换重要性，HGB + Set B）\n",
        imp.head(12).to_markdown(index=False, floatfmt=".5f"),
        "\n图: figures/recipient_curves.png、figures/recipient_importance.png",
    ]
    (config.REPORT_DIR / "recipient_profile.md").write_text(
        "\n".join(lines), encoding="utf-8")
    print(f"\n报告已写入 {config.REPORT_DIR / 'recipient_profile.md'}，图在 {FIG_DIR}/")


if __name__ == "__main__":
    main()

"""特征工程：Set A（上下文）与 Set B（上下文 + 客户历史）。

时间安全规则（proposal 第 5 节 "Prediction-time information"）：
  - 每个 campaign 的信息截止时间 cutoff = 该 campaign（type+id）的**首次观测发送时间**；
  - 历史特征只统计 sent_at < cutoff 的先前邮件；历史打开/点击事件还要求事件时间
    本身 < cutoff（"Historical response events will count only if they occurred
    before that cutoff"）；
  - Set A 只使用发送前可知的信息：campaign 主题/subject 设计指标（来自 campaigns 表）、
    发送日历特征（星期、小时、月份、节假日距离）。

排除的预测变量：client_id、原始 campaign_id、发送后状态字段（opened/clicked/purchased
时间戳等）、记录创建/更新时间——这些列不会进入特征矩阵。

用法（一般由 run_experiments 调用）：
    from src.features import build_features
    Xa, Xb, meta = build_features(sample, events)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

# 视为分类列的唯一值上限（备用；当前分类判定只用 dtype）
MAX_CARDINALITY_FOR_CAT = 60


# ---------------------------------------------------------------------------
# Set A: 上下文特征
# ---------------------------------------------------------------------------
def _calendar_features(sent_at: pd.Series) -> pd.DataFrame:
    """发送日历特征（发送时刻本身已知，无泄漏）。"""
    out = pd.DataFrame(index=sent_at.index)
    out["send_dow"] = sent_at.dt.dayofweek.astype("int8")
    out["send_hour"] = sent_at.dt.hour.astype("int8")
    out["send_month"] = sent_at.dt.month.astype("int8")
    out["send_is_weekend"] = (sent_at.dt.dayofweek >= 5).astype("int8")
    return out


def _holiday_distance_features(sent_at: pd.Series) -> pd.DataFrame:
    """距最近节假日/大促日的天数（来自 holidays.csv，发送前已知的年度日历）。"""
    out = pd.DataFrame(index=sent_at.index)
    out["days_to_holiday"] = np.nan
    out["days_from_holiday"] = np.nan
    hol_path = config.RAW_DIR / config.HOLIDAYS_FILENAME
    if not hol_path.exists():
        return out
    hol = pd.read_csv(hol_path)
    date_col = next((c for c in hol.columns if "date" in c.lower()), hol.columns[0])
    hol_dates = pd.to_datetime(hol[date_col], errors="coerce").dropna().dt.normalize()
    days = pd.Series(hol_dates.unique()).sort_values().reset_index(drop=True)
    if days.empty:
        return out
    pos = sent_at.dt.normalize().map(lambda d: days.searchsorted(d)).astype(int)
    nxt = days.iloc[np.clip(pos, 0, len(days) - 1)].to_numpy()
    prv = days.iloc[np.clip(pos - 1, 0, len(days) - 1)].to_numpy()
    sent_norm = sent_at.dt.normalize().to_numpy()
    out["days_to_holiday"] = (nxt - sent_norm) / np.timedelta64(1, "D")
    out["days_from_holiday"] = (sent_norm - prv) / np.timedelta64(1, "D")
    return out


def _campaign_context_features(sample: pd.DataFrame) -> pd.DataFrame:
    """campaigns 表的上下文特征（``camp_*`` 前缀列）：主题 + subject 设计指标等。

    分类/数值只按 dtype 判定（object/category/bool → one-hot 分类；
    数值列保持数值），避免把 subject_length 这类数值设计指标误判成分类。
    """
    cols = [c for c in sample.columns if c.startswith("camp_")]
    out = pd.DataFrame(index=sample.index)
    for c in cols:
        s = sample[c]
        if s.isna().all():
            continue  # 整列缺失 = 无信息（且会让 HistGradientBoosting 崩溃）
        is_cat = (s.dtype == object or s.dtype.name == "category"
                  or s.dtype == bool
                  or pd.api.types.is_string_dtype(s))
        if is_cat:
            out[c] = s.astype("category")
        else:
            out[c] = pd.to_numeric(s, errors="coerce")
    return out


def build_set_a(sample: pd.DataFrame, cutoff: pd.Series) -> pd.DataFrame:
    """Set A：campaign 主题 + subject/设计指标 + 发送日历。"""
    parts = [
        _campaign_context_features(sample),
        _calendar_features(cutoff),
        _holiday_distance_features(cutoff),
    ]
    return pd.concat(parts, axis=1)


# ---------------------------------------------------------------------------
# Set B: 历史特征（严格 cutoff 前信息）
# ---------------------------------------------------------------------------
def campaign_first_send(events: pd.DataFrame) -> pd.Series:
    """每个 campaign（type+id）的首次观测发送时间（名为 cutoff），作为信息截止线。"""
    return (events.groupby(["campaign_type", "campaign_id"], observed=True)["sent_at"]
            .min().rename("cutoff"))


def campaign_cutoffs(sample: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    """按样本原行序返回各 campaign 的首次观测发送时间。"""
    keys = ["campaign_type", "campaign_id"]
    cutoff = sample[keys].join(campaign_first_send(events), on=keys)["cutoff"]
    if cutoff.isna().any():
        raise ValueError("部分分析行缺少 campaign 首发时间")
    return cutoff


def _count_response_before_cutoff(left: pd.DataFrame, resp: pd.DataFrame,
                                  col: str) -> np.ndarray:
    """统计每个分析行上响应事件时间 < cutoff 的个数（按 left 的 orig_pos 回填）。

    响应总晚于发送，故 response < cutoff 自动蕴含 sent < cutoff，
    无需再对 sent_at 过滤（proposal §5 的 response-event 规则）。
    """
    resp = resp.dropna(subset=[col]).sort_values(col, kind="mergesort")
    resp = resp[["client_id", col]].copy()
    resp["rank"] = resp.groupby("client_id").cumcount()
    m = pd.merge_asof(left[["client_id", "cutoff", "orig_pos"]], resp,
                      left_on="cutoff", right_on=col, by="client_id",
                      direction="backward", allow_exact_matches=False)
    counts = m["rank"].fillna(-1).astype("int64").to_numpy() + 1
    return _scatter_back(len(left), m["orig_pos"].to_numpy(), counts)


def _scatter_back(n: int, pos: np.ndarray, values: np.ndarray) -> np.ndarray:
    """把按 merge 输出行序排列的 values 还原到样本原始行序。"""
    arr = np.full(n, np.nan)
    arr[pos] = values
    return arr


def build_history_features(sample: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Set B 增量历史特征（全部为 cutoff 前信息，向量化实现）。

    参数
    ----
    sample : 去重后的分析样本（每行一个 客户×campaign，first-send 行）
    events : 客户全部 email 渠道发送事件（bulk+trigger+transactional，去重前），
             含发送与打开/点击时间戳——对应 proposal 的
             "past email-contact and engagement history" 口径
    """
    cutoff_map = campaign_first_send(events).reset_index()
    an = sample[["message_id", "client_id", "sent_at"]].copy()
    if {"campaign_type", "campaign_id"}.issubset(sample.columns):
        an = an.merge(sample[["message_id", "campaign_type", "campaign_id"]],
                      on="message_id", how="left")
        an = an.merge(cutoff_map, on=["campaign_type", "campaign_id"], how="left")
    # 兜底：campaign 未匹配到 cutoff 时退回行内 sent_at（first-send 行二者相等）
    an["cutoff"] = an["cutoff"].fillna(an["sent_at"])
    n = len(an)
    an["orig_pos"] = np.arange(n, dtype=np.int64)

    ev = events[["client_id", "sent_at",
                 "opened_first_time_at", "clicked_first_time_at"]].copy()
    ev = ev.dropna(subset=["sent_at"])  # 缺 sent_at 的事件无法参与历史计数/merge_asof
    ev = ev.sort_values("sent_at", kind="mergesort").reset_index(drop=True)
    ev["rank_sent"] = ev.groupby("client_id").cumcount()
    ev_last = ev[["client_id", "sent_at", "rank_sent"]].rename(
        columns={"sent_at": "last_sent_at"})

    # merge_asof 要求 on 键全局有序；输出为默认 RangeIndex，用 orig_pos 还原行序
    left = an.sort_values("cutoff", kind="mergesort")

    m1 = pd.merge_asof(left, ev_last, left_on="cutoff", right_on="last_sent_at",
                       by="client_id", direction="backward",
                       allow_exact_matches=False)
    left30 = left.copy()
    left30["cutoff"] = left30["cutoff"] - pd.Timedelta(days=30)
    m2 = pd.merge_asof(left30, ev_last, left_on="cutoff", right_on="last_sent_at",
                       by="client_id", direction="backward",
                       allow_exact_matches=True)

    pos = m1["orig_pos"].to_numpy()
    rank1 = m1["rank_sent"].fillna(-1).astype("int64").to_numpy()
    rank30 = m2["rank_sent"].fillna(-1).astype("int64").to_numpy()
    n_prior = rank1 + 1                                        # sent_at < cutoff 的邮件数
    n_prior_30 = np.maximum(rank1 - rank30, 0)                 # 最近 30 天内邮件数
    days_since = ((m1["cutoff"] - m1["last_sent_at"]).dt.total_seconds() / 86400.0
                  ).to_numpy()                                 # 距上一封邮件天数
    open_count = _count_response_before_cutoff(left, ev, "opened_first_time_at")
    click_count = _count_response_before_cutoff(left, ev, "clicked_first_time_at")

    out = pd.DataFrame(index=sample.index)
    out["hist_emails_30d"] = _scatter_back(n, pos, n_prior_30)
    out["hist_emails_total"] = _scatter_back(n, pos, n_prior.astype("float64"))
    out["days_since_last_email"] = _scatter_back(n, pos, days_since)
    # open/click 计数已在 _count_response_before_cutoff 内部 scatter 回样本行序，
    # 这里不能再散射一次（此前的双重散射曾把计数打乱到相邻时间行上）
    out["hist_open_count"] = open_count.astype("float64")
    out["hist_click_count"] = click_count.astype("float64")
    total = out["hist_emails_total"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        out["hist_open_rate"] = np.where(
            total > 0, out["hist_open_count"].to_numpy() / total, np.nan)
        out["hist_click_rate"] = np.where(
            total > 0, out["hist_click_count"].to_numpy() / total, np.nan)
    out["no_history_flag"] = _scatter_back(n, pos, (n_prior == 0).astype("int8"))
    return out


def build_features(sample: pd.DataFrame,
                   events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """构建 Set A / Set B 特征矩阵，返回 (Xa, Xb, meta)。"""
    Xa = build_set_a(sample, campaign_cutoffs(sample, events))
    Xb_hist = build_history_features(sample, events)
    Xb = pd.concat([Xa, Xb_hist], axis=1)
    meta = {
        "set_a_columns": list(Xa.columns),
        "set_b_extra_columns": list(Xb_hist.columns),
        "no_history_share": float(Xb_hist["no_history_flag"].mean()),
    }
    return Xa, Xb, meta

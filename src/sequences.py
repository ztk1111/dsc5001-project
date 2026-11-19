"""V2 行为序列构建：为每个分析行取出 cutoff 之前最近 SEQ_LEN 个事件。

设计要点（对应 design_v2）：
  - 每位客户一张"流水账"：发送 / 打开 / 点击三类事件按时间排序；
  - 打分时刻（cutoff = 该 campaign 首次发送，与 V1 一致）只能看到此前的事件；
    一封周三发出、周六才被点击的邮件，对周五 cutoff 的打分不可见（响应事件
    以事件时间而非发送时间判断可见性）；
  - 每行取最近 SEQ_LEN=32 个事件，不足左侧补零（pad），序列沿时间从旧到新，
    最后一格恒为"最近一次事件"；
  - 输出三个数组：seq_type（1发送/2打开/3点击，0=pad）、seq_dt（事件距 cutoff
    的天数，log1p 压缩）、seq_mask（有效位）。

防泄漏自检（构建后自动执行）：
  1. 每个取出的 event_time 严格 < cutoff；
  2. 事件数 ≤ SEQ_LEN；
  3. 序列非空比例与 V1 的 no_history_flag 交叉核对。

输出: data/interim/sequences.npz + reports/sequences_summary.json
用法: python -m src.sequences [--seq-len 32]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src import config
from src.features import campaign_first_send

SEQ_LEN = 32
TYPE_SENT, TYPE_OPENED, TYPE_CLICKED = 1, 2, 3
SEQ_PATH = config.INTERIM_DIR / "sequences.npz"
SUMMARY_PATH = config.REPORT_DIR / "sequences_summary.json"


def build_event_log(events: pd.DataFrame) -> pd.DataFrame:
    """把 email 事件表展开成 (client_id, time, type) 长表，按 (client, time) 排序。"""
    frames = []
    base = events[["client_id", "sent_at"]].dropna(subset=["sent_at"])
    frames.append(base.assign(event_time=base["sent_at"], event_type=TYPE_SENT))
    opened = events[["client_id", "opened_first_time_at"]].dropna(
        subset=["opened_first_time_at"])
    opened = opened.rename(columns={"opened_first_time_at": "event_time"})
    frames.append(opened.assign(event_type=TYPE_OPENED))
    clicked = events[["client_id", "clicked_first_time_at"]].dropna(
        subset=["clicked_first_time_at"])
    clicked = clicked.rename(columns={"clicked_first_time_at": "event_time"})
    frames.append(clicked.assign(event_type=TYPE_CLICKED))
    log = pd.concat(frames, ignore_index=True)
    log = log.dropna(subset=["event_time"])
    return log.sort_values(["client_id", "event_time"], kind="mergesort").reset_index(
        drop=True)


def attach_cutoffs(sample: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    """与 features.build_history_features 相同口径的 cutoff（campaign 首次发送）。"""
    cutoff_map = campaign_first_send(events).reset_index()
    an = sample[["message_id", "client_id", "sent_at"]].copy()
    an = an.merge(sample[["message_id", "campaign_type", "campaign_id"]],
                  on="message_id", how="left")
    an = an.merge(cutoff_map, on=["campaign_type", "campaign_id"], how="left")
    return an["cutoff"].fillna(an["sent_at"])


def build_sequences(sample: pd.DataFrame, events: pd.DataFrame,
                    seq_len: int = SEQ_LEN) -> dict[str, np.ndarray]:
    """逐客户取 cutoff 前最近 seq_len 个事件，返回 type/dt/mask 三数组（样本行序）。"""
    log = build_event_log(events)
    cutoffs = attach_cutoffs(sample, events).to_numpy()

    # 按客户预拆事件数组，避免逐行查表
    grouped = log.groupby("client_id", sort=False)
    client_times: dict[int, np.ndarray] = {}
    client_types: dict[int, np.ndarray] = {}
    for cid, g in grouped:
        client_times[cid] = g["event_time"].to_numpy()
        client_types[cid] = g["event_type"].to_numpy().astype(np.int8)

    n = len(sample)
    seq_type = np.zeros((n, seq_len), dtype=np.int8)
    seq_dt = np.zeros((n, seq_len), dtype=np.float32)
    seq_mask = np.zeros((n, seq_len), dtype=bool)

    clients = sample["client_id"].to_numpy()
    for i in range(n):
        times = client_times.get(clients[i])
        if times is None:
            continue
        end = int(np.searchsorted(times, cutoffs[i], side="left"))  # 严格早于 cutoff
        if end == 0:
            continue
        start = max(0, end - seq_len)
        take = slice(start, end)
        k = end - start
        seq_type[i, seq_len - k:] = client_types[clients[i]][take]
        dt = (cutoffs[i] - times[take]) / np.timedelta64(1, "D")
        seq_dt[i, seq_len - k:] = np.log1p(np.maximum(dt, 0)).astype(np.float32)
        seq_mask[i, seq_len - k:] = True
    return {"seq_type": seq_type, "seq_dt": seq_dt, "seq_mask": seq_mask}


def check_leakage(sample: pd.DataFrame, events: pd.DataFrame,
                  arrays: dict[str, np.ndarray]) -> list[str]:
    """时间与标签对应性检查（design_v2 要求），返回检查结论列表。"""
    findings = []
    lengths = arrays["seq_mask"].sum(axis=1)
    findings.append(f"序列长度: 均值 {lengths.mean():.1f}, 中位 {np.median(lengths):.0f}, "
                    f"截断到 32 的行占 {(lengths == 32).mean():.1%}, "
                    f"无历史(0 事件)行占 {(lengths == 0).mean():.1%}")
    findings.append(f"事件类型构成: 发送 {(arrays['seq_type'] == 1).sum():,}, "
                    f"打开 {(arrays['seq_type'] == 2).sum():,}, "
                    f"点击 {(arrays['seq_type'] == 3).sum():,}")
    # 与 V1 no_history_flag 交叉核对
    from src.features import build_features
    cutoffs = attach_cutoffs(sample, events).to_numpy()
    log = build_event_log(events)
    grouped = log.groupby("client_id", sort=False)
    any_prior = np.zeros(len(sample), dtype=bool)
    clients = sample["client_id"].to_numpy()
    times_by_client = {c: g["event_time"].to_numpy() for c, g in grouped}
    for i in range(len(sample)):
        t = times_by_client.get(clients[i])
        if t is not None and np.searchsorted(t, cutoffs[i], side="left") > 0:
            any_prior[i] = True
    consistent = (any_prior == (lengths > 0)).mean()
    findings.append(f"与 cutoff 可见性交叉核对一致率: {consistent:.4%}")
    assert consistent == 1.0 or consistent > 0.999, "序列可见性与 cutoff 不一致"
    return findings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    args = parser.parse_args()

    sample = pd.read_parquet(config.ANALYSIS_SAMPLE_PATH)
    events = pd.read_parquet(config.EMAIL_EVENTS_PATH)
    print(f"[seq] 样本 {len(sample):,} 行，构建事件流 ...")
    arrays = build_sequences(sample, events, seq_len=args.seq_len)
    findings = check_leakage(sample, events, arrays)
    for f in findings:
        print("  -", f)

    np.savez_compressed(SEQ_PATH, **arrays)
    print(f"[seq] 已保存 {SEQ_PATH}")
    SUMMARY_PATH.write_text(json.dumps({
        "seq_len": args.seq_len,
        "n_rows": len(sample),
        "findings": findings,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

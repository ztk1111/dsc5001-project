"""全量归档流式抽样（proposal 第 3 节的 fallback 方案）。

背景：demo 的 bulk email 仅覆盖 24 天 / 18 个 campaign（见 audit_report.md），
无法支撑"30 天历史构建期 + 时序切分"的分析设计，因此按 proposal 预案改用
全量归档（7.21 亿条，21.5 GB gz，下载见 download_data --full），流式读取并
**按客户标识符哈希固定抽样**——规则只依赖 client_id，不依赖任何结果变量；
提高保留率得到的是原样本的超集，保证可复现。

抽样后保留被抽中客户的**全部 email 渠道记录**（bulk+trigger+transactional，
历史特征需要完整邮件轨迹），非 email 渠道直接丢弃。

输出: data/raw/full_email_sample.csv（列同 messages 表的 8 个关键列，
供 prepare_data --messages 使用）

用法：
    python -m src.sample_full_archive                     # 默认保留率 0.15%
    python -m src.sample_full_archive --keep-rate 0.002   # 目标 10–30 万分析行
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.config import resolve_column

NEEDED_KEYS = ("message_id", "client_id", "campaign_id", "campaign_type",
               "channel", "sent_at", "opened_first_time_at",
               "clicked_first_time_at")
CHUNK_ROWS = 2_000_000


def _client_hash_uniform(client_ids: pd.Series) -> np.ndarray:
    """client_id -> [0,1) 均匀哈希（md5 前 8 字节 / 2^64）。确定性、与结果无关。"""
    raw = client_ids.astype("string").fillna("__na__").to_numpy()
    hashed = np.fromiter(
        (int.from_bytes(hashlib.md5(s.encode()).digest()[:8], "big") / 2**64
         for s in raw),
        dtype="float64", count=len(raw))
    return hashed


def stream_sample(src: Path, dest: Path, keep_rate: float,
                  chunk_rows: int = CHUNK_ROWS) -> pd.DataFrame:
    """流式读取全量 gz，保留哈希 < keep_rate 的客户的 email 行。"""
    header = pd.read_csv(src, nrows=0)
    cols = list(header.columns)
    usecols = [c for c in (resolve_column(cols, k) for k in NEEDED_KEYS) if c]
    rename = {resolve_column(cols, k): k for k in NEEDED_KEYS
              if resolve_column(cols, k)}

    kept_chunks: list[pd.DataFrame] = []
    total_rows = kept_rows = 0
    reader = pd.read_csv(src, usecols=usecols, chunksize=chunk_rows,
                         compression="gzip" if src.suffix == ".gz" else None)
    for i, chunk in enumerate(reader):
        total_rows += len(chunk)
        chunk = chunk.rename(columns=rename)
        chunk = chunk[chunk["channel"] == config.CHANNEL_EMAIL]
        mask = _client_hash_uniform(chunk["client_id"]) < keep_rate
        kept = chunk.loc[mask]
        kept_rows += len(kept)
        kept_chunks.append(kept)
        if i % 10 == 0:
            print(f"  chunk {i}: 累计读取 {total_rows:,} 行，"
                  f"保留 email 行 {kept_rows:,}")
    out = pd.concat(kept_chunks, ignore_index=True)
    out.to_csv(dest, index=False)
    print(f"完成: 读取 {total_rows:,} 行，保留 {len(out):,} 行 email 记录 "
          f"（约 {keep_rate:.4%} 客户），已写入 {dest}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path,
                        default=config.RAW_DIR / "messages.csv.gz")
    parser.add_argument("--dest", type=Path,
                        default=config.RAW_DIR / "full_email_sample.csv")
    parser.add_argument("--keep-rate", type=float, default=0.0015,
                        help="客户保留率（哈希阈值）。0.0015 ≈ 目标 10–30 万分析行")
    args = parser.parse_args()

    if not args.src.exists():
        raise SystemExit(
            f"未找到全量归档 {args.src}。请先运行: python -m src.download_data --full\n"
            "（21.5 GB，支持断点续传；下载完成后重新运行本脚本）")

    print(f"流式抽样 {args.src}（keep_rate={args.keep_rate}）...")
    out = stream_sample(args.src, args.dest, args.keep_rate)
    n_clients = out["client_id"].nunique()
    n_bulk = int(((out["campaign_type"] == config.CAMPAIGN_TYPE_BULK)).sum())
    print(f"抽样客户数: {n_clients:,}；bulk email 行: {n_bulk:,}")
    print("\n下一步: python -m src.prepare_data "
          f"--messages {args.dest}\n"
          "        python -m src.run_experiments")


if __name__ == "__main__":
    main()

"""时序数据划分（proposal 第 5 节 "Temporal separation"）。

规则：
  1. 丢弃数据起始 HISTORY_BUILDUP_DAYS(30) 天内的分析行——该窗口只用于构建历史特征；
  2. campaign 按其首次发送时间排序，最早约 DEV_FRACTION(80%) 进开发集，
     最新 20% 作为不被触碰的 future holdout；同一 campaign 的所有行始终同侧；
  3. 开发集内部按 campaign 首发时间切成 N_EXPANDING_FOLDS+1 个连续块，
     构造 N 个扩展窗口折：train = 块[0..i]，valid = 块[i+1]；
  4. 训练标签必须成熟：train 行 sent_at + 7 天 <= valid 块最早发送时间
     （gap 覆盖 7 天响应窗口）；train 中不成熟的行被剔除，valid 完整保留。

索引约定：SplitResult.train/valid 都是 **eligible 框内** 的位置索引；
make_temporal_splits 返回的 eligible 带 `_sample_pos` 列，可把特征矩阵
按 `X.iloc[eligible["_sample_pos"]]` 切到同一行序。

用法：
    from src.split import make_temporal_splits
    eligible, splits = make_temporal_splits(sample)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config

KEY = ["campaign_type", "campaign_id"]


@dataclass
class SplitResult:
    """一份划分（train/valid 为 eligible 框内的位置索引）。"""
    name: str
    train: np.ndarray
    valid: np.ndarray
    train_cutoff: pd.Timestamp   # train 允许的最大 sent_at（含 7 天成熟 gap）
    valid_start: pd.Timestamp    # valid 块的最早 sent_at

    def describe(self, eligible: pd.DataFrame) -> str:
        tr, va = eligible.iloc[self.train], eligible.iloc[self.valid]
        return (f"{self.name}: train {len(tr):,} 行 "
                f"[{tr['sent_at'].min()} ~ {tr['sent_at'].max()}], "
                f"valid {len(va):,} 行 "
                f"[{va['sent_at'].min()} ~ {va['sent_at'].max()}]")


def _campaign_first_send(sample: pd.DataFrame) -> pd.Series:
    return sample.groupby(KEY, observed=True)["sent_at"].min()


def make_temporal_splits(
        sample: pd.DataFrame,
        buildup_days: int | None = None,
) -> tuple[pd.DataFrame, dict[str, SplitResult]]:
    """构造 holdout + 开发集内 3 个扩展窗口折，返回 (eligible, splits)。

    eligible 为剔除历史构建期后的分析样本（含 `_sample_pos` 原始行号），
    splits 含 fold1..fold3 与 holdout，索引均为 eligible 内的位置。
    buildup_days 仅在诊断冒烟时覆盖（正式实验使用 config 的冻结值）。
    """
    buildup = config.HISTORY_BUILDUP_DAYS if buildup_days is None else buildup_days
    eligible_pos = np.flatnonzero(
        (sample["sent_at"]
         >= sample["sent_at"].min() + pd.Timedelta(days=buildup)).to_numpy())
    eligible = sample.iloc[eligible_pos].reset_index(drop=True)
    eligible["_sample_pos"] = eligible_pos
    print(f"[split] 剔除历史构建期（前 {buildup} 天）: "
          f"{len(sample) - len(eligible):,} 行，剩余 {len(eligible):,} 行")
    if len(eligible) == 0:
        raise SystemExit(
            f"[split] 错误：剔除 {buildup} 天历史构建期后没有剩余行。"
            "demo 的 bulk email 仅覆盖 24 天（见 audit_report.md），无法支撑 "
            "30 天构建期 + 时序切分的设计——请按 proposal 预案改用全量归档"
            "（python -m src.sample_full_archive）。冒烟测试可用 "
            "--buildup-days 0 覆盖。")

    first_send = _campaign_first_send(eligible).sort_values(kind="mergesort")
    n_campaigns = len(first_send)
    n_dev = int(np.floor(n_campaigns * config.DEV_FRACTION))
    dev_camps = first_send.index[:n_dev]
    hold_start = first_send.iloc[n_dev]
    print(f"[split] campaign 总数 {n_campaigns:,}：开发 {n_dev:,} / "
          f"holdout {n_campaigns - n_dev:,}（holdout 起点 {hold_start}）")

    row_key = pd.MultiIndex.from_frame(eligible[KEY])
    in_dev = row_key.isin(dev_camps)
    dev_pos = np.flatnonzero(in_dev)

    # 开发 campaign 按首发时间切成 n_folds+1 个连续块，行继承其 campaign 的块号
    dev_first = first_send.loc[dev_camps]
    blocks = np.array_split(np.arange(len(dev_first)), config.N_EXPANDING_FOLDS + 1)
    camp_block = np.full(len(dev_first), -1, dtype=int)
    for b, idxs in enumerate(blocks):
        camp_block[idxs] = b
    row_block = (pd.Series(camp_block, index=dev_first.index)
                 .reindex(row_key).fillna(-1).astype(int).to_numpy())

    splits: dict[str, SplitResult] = {}
    for i in range(config.N_EXPANDING_FOLDS):
        valid_b = i + 1
        valid_mask = row_block == valid_b
        valid_start = eligible.loc[valid_mask, "sent_at"].min()
        mature = (eligible["sent_at"]
                  + pd.Timedelta(days=config.CLICK_WINDOW_DAYS)
                  <= valid_start).to_numpy()
        train_mask = (row_block < valid_b) & mature
        splits[f"fold{i + 1}"] = SplitResult(
            name=f"fold{i + 1}",
            train=np.flatnonzero(train_mask),
            valid=np.flatnonzero(valid_mask),
            train_cutoff=valid_start - pd.Timedelta(days=config.CLICK_WINDOW_DAYS),
            valid_start=valid_start,
        )

    # holdout：train = 开发集中标签已成熟的行，valid = 全部 holdout 行
    mature_all = (eligible["sent_at"]
                  + pd.Timedelta(days=config.CLICK_WINDOW_DAYS)
                  <= hold_start).to_numpy()
    splits["holdout"] = SplitResult(
        name="holdout",
        train=dev_pos[mature_all[dev_pos]],
        valid=np.flatnonzero(~in_dev),
        train_cutoff=hold_start - pd.Timedelta(days=config.CLICK_WINDOW_DAYS),
        valid_start=hold_start,
    )
    return eligible, splits


def describe_splits(eligible: pd.DataFrame, splits: dict[str, SplitResult]) -> None:
    for s in splits.values():
        print("  " + s.describe(eligible))

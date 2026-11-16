"""数据准备：从原始消息表构建分析样本（proposal 第 3 节口径）。

步骤：
  1. 过滤：仅保留 bulk 促销 email（channel=email 且 campaign_type=bulk），
     排除 trigger 与 transactional 消息；
  2. 去重：分析单元为 客户×campaign 的 email，重复发送按固定 first-send 规则
     保留最早一封（同一时间则取 message_id 最小，规则固定可复现）；
  3. 标签：clicked_first_time_at - sent_at ∈ [0, 7天] 记为 1；无点击或 7 天后
     点击记为 0；但"发送时间 + 7 天 > 数据末尾"的行标签窗口不成熟，直接排除；
     点击早于发送的异常行同样排除；
  4. 连接 campaigns 表（键 = campaign_type + campaign_id）取上下文特征字段。

输出: data/interim/analysis_sample.parquet + reports/prepare_summary.json

用法: python -m src.prepare_data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src import config
from src.audit_data import load_messages
from src.config import resolve_column


def filter_bulk_emails(messages: pd.DataFrame) -> pd.DataFrame:
    """步骤 1：仅保留 bulk 促销 email。"""
    mask = (messages["channel"] == config.CHANNEL_EMAIL) & (
        messages["campaign_type"] == config.CAMPAIGN_TYPE_BULK)
    out = messages.loc[mask].copy()
    print(f"[1] 过滤 bulk email: {len(messages):,} -> {len(out):,} 行")
    out = out.dropna(subset=["sent_at", "client_id", "campaign_id"])
    print(f"    剔除 sent_at/client_id/campaign_id 缺失后: {len(out):,} 行")
    return out


def dedupe_first_send(bulk: pd.DataFrame) -> pd.DataFrame:
    """步骤 2：客户×campaign 保留首次发送（first-send 规则，固定并列序）。"""
    before = len(bulk)
    bulk = bulk.sort_values(["sent_at", "message_id"], kind="mergesort")
    out = (bulk.groupby(["client_id", "campaign_type", "campaign_id"], sort=False)
           .head(1)
           .reset_index(drop=True))
    print(f"[2] first-send 去重: {before:,} -> {len(out):,} 行"
          f"（重复发送 {before - len(out):,} 条被合并）")
    return out


def build_labels(dedupe: pd.DataFrame) -> pd.DataFrame:
    """步骤 3：构造 7 天点击标签，排除窗口不成熟与时间戳异常的行。"""
    n0 = len(dedupe)
    anomaly = dedupe["clicked_first_time_at"].notna() & (
        dedupe["clicked_first_time_at"] < dedupe["sent_at"])
    out = dedupe.loc[~anomaly].copy()
    print(f"[3] 剔除点击早于发送的异常行: {n0 - len(out):,}")

    data_end = out["sent_at"].max()
    mature = out["sent_at"] + pd.Timedelta(days=config.CLICK_WINDOW_DAYS) <= data_end
    print(f"    排除标签窗口不成熟行（+{config.CLICK_WINDOW_DAYS}天 > {data_end}）: "
          f"{int((~mature).sum()):,}")
    out = out.loc[mature].copy()

    delta = out["clicked_first_time_at"] - out["sent_at"]
    out["clicked_7d"] = (
        out["clicked_first_time_at"].notna()
        & (delta >= pd.Timedelta(0))
        & (delta <= pd.Timedelta(days=config.CLICK_WINDOW_DAYS))
    ).astype("int8")
    print(f"    最终样本 {len(out):,} 行，7 天点击率 = {out['clicked_7d'].mean():.4%}")
    out["data_end"] = data_end
    return out


def join_campaigns(sample: pd.DataFrame) -> pd.DataFrame:
    """步骤 4：连接 campaigns 表（campaign_type + campaign_id 才是唯一键）。

    campaigns 的非键列统一加 ``camp_`` 前缀，features.py 只把 ``camp_*`` 列
    视为 Set A 的 campaign 上下文特征；campaign 完成度统计（total_count）与
    started_at/finished_at（完成时间）按 proposal 不作为预测变量，直接不并入。
    """
    camp_path = config.RAW_DIR / config.CAMPAIGNS_FILENAME
    if not camp_path.exists():
        print("[4] campaigns.csv 缺失，跳过连接（Set A 部分特征将不可用）。")
        return sample
    camp = pd.read_csv(camp_path)
    key_c = ["campaign_type", "campaign_id"]
    for c in key_c:
        if c not in camp.columns:
            alt = resolve_column(list(camp.columns), c)
            if not alt:
                print(f"[4] campaigns 表缺少键列 {c}，跳过连接。")
                return sample
            camp = camp.rename(columns={alt: c})
    drop_cols = [c for c in ("channel", "total_count", "started_at", "finished_at")
                 if c in camp.columns]
    camp = camp.drop(columns=drop_cols)
    feature_cols = [c for c in camp.columns if c not in key_c]
    camp = camp.rename(columns={c: f"camp_{c}" for c in feature_cols})
    # 保留每个键的首行并去重，避免一对多放大样本
    camp = camp.drop_duplicates(subset=key_c)
    merged = sample.merge(camp, on=key_c, how="left", validate="many_to_one")
    matched = merged["camp_topic"].notna().mean() if "camp_topic" in merged.columns else float("nan")
    print(f"[4] 连接 campaigns 表: 匹配率 {matched:.2%}" if pd.notna(matched)
          else "[4] 连接 campaigns 表完成")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--messages", type=Path,
        default=config.RAW_DIR / config.MESSAGES_DEMO_FILENAME,
        help="消息表路径（默认 demo；全量抽样后传 full_email_sample.csv）")
    args = parser.parse_args()

    msg_path = args.messages
    if not msg_path.exists():
        raise SystemExit(f"未找到 {msg_path}，请先运行 python -m src.download_data")

    print(f"读取消息表: {msg_path}")
    messages = load_messages(msg_path)
    bulk = filter_bulk_emails(messages)
    dedupe = dedupe_first_send(bulk)
    labelled = build_labels(dedupe)
    sample = join_campaigns(labelled)

    config.INTERIM_DIR.mkdir(exist_ok=True)
    sample.to_parquet(config.ANALYSIS_SAMPLE_PATH, index=False)
    # 历史（Set B）事件表：客户全部 email 渠道消息（proposal 的
    # "past email-contact and engagement history"口径，含 trigger/transactional）
    events_cols = ["message_id", "client_id", "campaign_type", "campaign_id",
                   "sent_at", "opened_first_time_at", "clicked_first_time_at"]
    email_events = messages[messages["channel"] == config.CHANNEL_EMAIL]
    email_events[events_cols].to_parquet(config.EMAIL_EVENTS_PATH, index=False)
    print(f"\n分析样本已保存: {config.ANALYSIS_SAMPLE_PATH}")
    print(f"历史事件表已保存: {config.EMAIL_EVENTS_PATH}（{len(email_events):,} 行）")

    summary = {
        "n_raw_messages": int(len(messages)),
        "n_bulk_email": int(len(bulk)),
        "n_after_dedupe": int(len(dedupe)),
        "n_analysis_sample": int(len(sample)),
        "click_rate_7d": float(sample["clicked_7d"].mean()),
        "n_clients": int(sample["client_id"].nunique()),
        "n_campaigns": int(sample.groupby(["campaign_type", "campaign_id"]).ngroups),
        "sent_min": str(sample["sent_at"].min()),
        "sent_max": str(sample["sent_at"].max()),
    }
    config.PREPARE_SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"准备摘要已保存: {config.PREPARE_SUMMARY_PATH}")
    print("\n下一步: python -m src.run_experiments")


if __name__ == "__main__":
    main()

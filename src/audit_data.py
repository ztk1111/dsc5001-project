"""数据审计脚本（proposal Week 1 里程碑）。

对 messages-demo.csv 及附表做三类审计，回答 proposal 第 3 节的问题：
  1. 时间覆盖 (time coverage)：发送时间范围、月度消息量、按渠道/campaign 类型的分布；
  2. 重复客户覆盖 (repeated-customer coverage)：客户数、人均消息数、有历史可用的客户占比
     —— 用于判断 demo 的历史特征是否足够完整，或需要改用全量归档；
  3. 标签完整度 (label completeness)：sent/opened/clicked 时间戳缺失率、
     点击早于发送等时间戳异常、数据尾部标签窗口不成熟的比例。

同时审计 campaigns 表的连接键完整性（campaign_type + campaign_id 才是唯一键）。

输出：
  reports/audit_report.md     人读报告
  reports/audit_summary.json  机器可读摘要（供后续 prepare 阶段引用）

用法： python -m src.audit_data [--messages PATH] [--sample-rows N]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.config import resolve_column


def load_messages(path: Path, sample_rows: int | None = None) -> pd.DataFrame:
    """读取消息表，只保留审计所需列并解析时间戳。"""
    header = pd.read_csv(path, nrows=0)
    cols = list(header.columns)
    need_keys = (
        "message_id", "client_id", "campaign_id", "campaign_type",
        "channel", "sent_at", "opened_first_time_at", "clicked_first_time_at",
    )
    usecols = [c for c in (resolve_column(cols, k) for k in need_keys) if c]
    missing = [k for k, c in zip(need_keys, (resolve_column(cols, k) for k in need_keys)) if not c]
    if missing:
        print(f"[警告] 以下关键列未在表头中找到（候选名不匹配）: {missing}")
        print(f"       实际表头: {cols}")
    df = pd.read_csv(path, usecols=usecols)
    if sample_rows:
        df = df.sample(n=min(sample_rows, len(df)), random_state=config.RANDOM_SEED)
    rename = {}
    for key in need_keys:
        src = resolve_column(list(df.columns), key)
        if src:
            rename[src] = key
    df = df.rename(columns=rename)
    for col in ("sent_at", "opened_first_time_at", "clicked_first_time_at"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def audit_time_coverage(df: pd.DataFrame, summary: dict) -> str:
    """时间覆盖审计，返回 markdown 片段。"""
    lines = ["## 1. 时间覆盖 (Time Coverage)\n"]
    sent = df["sent_at"].dropna()
    lines.append(f"- 消息总数: {len(df):,}")
    lines.append(f"- 发送时间范围: {sent.min()} ~ {sent.max()}"
                 f"（跨度 {(sent.max() - sent.min()).days} 天）")
    lines.append(f"- sent_at 缺失: {df['sent_at'].isna().mean():.2%}\n")

    lines.append("### 按渠道 × campaign 类型\n")
    ct = df.groupby(["channel", "campaign_type"], dropna=False).size().reset_index(name="n")
    ct["share"] = ct["n"] / ct["n"].sum()
    lines.append(ct.to_markdown(index=False))

    monthly = sent.dt.to_period("M").value_counts().sort_index()
    lines.append("\n### 月度消息量（sent_at）\n")
    lines.append("```")
    lines.append(monthly.to_string())
    lines.append("```")

    bulk_email = df[(df["channel"] == config.CHANNEL_EMAIL)
                    & (df["campaign_type"] == config.CAMPAIGN_TYPE_BULK)]
    bulk_sent = bulk_email["sent_at"].dropna()
    lines.append(f"\n- **bulk email 子集（分析对象）**: {len(bulk_email):,} 条"
                 f"（占全部 {len(bulk_email) / max(len(df), 1):.2%}）")
    if len(bulk_sent):
        lines.append(f"- bulk email 时间范围: {bulk_sent.min()} ~ {bulk_sent.max()}"
                     f"（{(bulk_sent.max() - bulk_sent.min()).days} 天）")
        n_campaigns = bulk_email.groupby(["campaign_type", "campaign_id"]).ngroups
        lines.append(f"- bulk email campaign 数（type+id 唯一键）: {n_campaigns:,}\n")

    summary["time_coverage"] = {
        "n_messages": int(len(df)),
        "sent_min": str(sent.min()), "sent_max": str(sent.max()),
        "n_bulk_email": int(len(bulk_email)),
        "n_bulk_email_campaigns": int(bulk_email.groupby(
            ["campaign_type", "campaign_id"]).ngroups) if len(bulk_email) else 0,
        "sent_missing_rate": float(df["sent_at"].isna().mean()),
    }
    return "\n".join(lines)


def audit_repeat_customers(df: pd.DataFrame, summary: dict) -> str:
    """重复客户覆盖审计：判断历史特征（Set B）在 demo 上是否可行。"""
    lines = ["\n## 2. 重复客户覆盖 (Repeated-Customer Coverage)\n"]
    bulk = df[(df["channel"] == config.CHANNEL_EMAIL)
              & (df["campaign_type"] == config.CAMPAIGN_TYPE_BULK)].copy()
    bulk = bulk.dropna(subset=["client_id", "sent_at"]).sort_values("sent_at")

    per_client = bulk.groupby("client_id").size()
    n_clients = len(per_client)
    lines.append(f"- bulk email 覆盖客户数: {n_clients:,}")
    lines.append(f"- 人均 bulk email 数: 均值 {per_client.mean():.2f}，"
                 f"中位数 {per_client.median():.0f}，最大 {per_client.max():,}")
    for k in (2, 3, 5):
        share = (per_client >= k).mean()
        lines.append(f"- 收到 ≥{k} 封 bulk email 的客户占比: {share:.2%}")

    # Set B 口径的历史可用性：任意 email（含 trigger/transactional）作为先前邮件
    emails = (df[df["channel"] == config.CHANNEL_EMAIL]
              .dropna(subset=["client_id", "sent_at"])
              .sort_values("sent_at", kind="mergesort"))
    merged = pd.merge_asof(
        bulk[["client_id", "sent_at"]].sort_values("sent_at", kind="mergesort"),
        emails[["client_id", "sent_at"]],
        on="sent_at", by="client_id",
        direction="backward", allow_exact_matches=False,
        suffixes=("", "_prior"))
    has_prior_any = merged["sent_at_prior"].notna().to_numpy()
    has_prior_bulk = bulk.groupby("client_id").cumcount() > 0
    lines.append(f"- 存在更早 **bulk** email 的分析行占比: "
                 f"{has_prior_bulk.mean():.2%}")
    lines.append(f"- 存在更早 **任意 email**（Set B 口径）的分析行占比: "
                 f"{has_prior_any.mean():.2%}")

    summary["repeat_customers"] = {
        "n_clients": int(n_clients),
        "mean_emails_per_client": float(per_client.mean()),
        "median_emails_per_client": float(per_client.median()),
        "share_clients_ge2": float((per_client >= 2).mean()),
        "share_rows_with_prior_bulk_email": float(has_prior_bulk.mean()),
        "share_rows_with_prior_email_any": float(has_prior_any.mean()),
    }
    share = summary["repeat_customers"]["share_rows_with_prior_email_any"]
    verdict = "充足" if share >= 0.5 else "偏低（考虑改用全量归档）"
    lines.append(f"- **结论**: Set B 历史可用性行占比 = {share:.2%}，"
                 f"历史特征可行性: {verdict}\n")
    return "\n".join(lines)


def audit_labels(df: pd.DataFrame, summary: dict) -> str:
    """标签完整度审计：7 天点击标签的可行性与时间戳质量。"""
    lines = ["\n## 3. 标签完整度 (Label Completeness)\n"]
    bulk = df[(df["channel"] == config.CHANNEL_EMAIL)
              & (df["campaign_type"] == config.CAMPAIGN_TYPE_BULK)].copy()

    for col, label in (("opened_first_time_at", "opened"),
                       ("clicked_first_time_at", "clicked")):
        rate = bulk[col].notna().mean()
        lines.append(f"- bulk email {label}_first_time_at 非缺失率: {rate:.2%}")

    valid = bulk.dropna(subset=["sent_at"]).copy()
    click = valid["clicked_first_time_at"]
    clicked = click.notna()
    neg_dt = (click < valid["sent_at"]) & clicked
    lines.append(f"- 点击时间早于发送时间（异常行）: {int(neg_dt.sum()):,}"
                 f"（{neg_dt.mean():.4%}）")

    within = (click - valid["sent_at"]) <= pd.Timedelta(days=config.CLICK_WINDOW_DAYS)
    label_pos = clicked & (click >= valid["sent_at"]) & within
    lines.append(f"- 7 天内点击率（正类占比，未过滤标签窗口成熟度）: {label_pos.mean():.2%}")

    # 标签窗口成熟度：发送时间距数据末尾不足 7 天的行无法观测完整标签
    data_end = valid["sent_at"].max()
    immature = valid["sent_at"] > data_end - pd.Timedelta(days=config.CLICK_WINDOW_DAYS)
    lines.append(f"- 标签窗口不成熟（距数据末尾 <{config.CLICK_WINDOW_DAYS} 天）: "
                 f"{int(immature.sum()):,}（{immature.mean():.2%}）→ 这些行将被排除\n")

    summary["labels"] = {
        "open_rate": float(valid["opened_first_time_at"].notna().mean()),
        "click_rate_7d_raw": float(label_pos.mean()),
        "n_click_before_sent_anomaly": int(neg_dt.sum()),
        "n_immature_label_rows": int(immature.sum()),
        "immature_share": float(immature.mean()),
    }
    return "\n".join(lines)


def audit_campaigns(messages: pd.DataFrame, summary: dict) -> str:
    """campaigns 表连接键与特征字段审计。"""
    lines = ["\n## 4. campaigns 表审计\n"]
    camp_path = config.RAW_DIR / config.CAMPAIGNS_FILENAME
    if not camp_path.exists():
        lines.append("- campaigns.csv 不存在，跳过。")
        return "\n".join(lines)
    camp = pd.read_csv(camp_path)
    lines.append(f"- 行数 {len(camp):,}，列: {list(camp.columns)}")

    key_cols = [resolve_column(list(camp.columns), "campaign_type") or "campaign_type",
                resolve_column(list(camp.columns), "campaign_id") or "campaign_id"]
    lines.append(f"- 唯一 campaign 键数: "
                 f"{camp.groupby(key_cols).ngroups:,}（type+id）")

    bulk_keys = set(map(tuple, camp[camp[key_cols[0]] == config.CAMPAIGN_TYPE_BULK]
                        [key_cols].dropna().values.tolist()))
    msg_bulk = messages[(messages["channel"] == config.CHANNEL_EMAIL)
                        & (messages["campaign_type"] == config.CAMPAIGN_TYPE_BULK)]
    msg_keys = set(map(tuple, msg_bulk[["campaign_type", "campaign_id"]]
                       .dropna().values.tolist()))
    matched = len(bulk_keys & msg_keys)
    lines.append(f"- bulk email campaign 在 campaigns 表中的匹配率: "
                 f"{matched / max(len(msg_keys), 1):.2%}"
                 f"（{matched}/{len(msg_keys)}）\n")
    summary["campaigns"] = {
        "n_rows": int(len(camp)),
        "columns": list(camp.columns),
        "n_bulk_campaign_keys": len(bulk_keys),
        "bulk_email_match_rate": matched / max(len(msg_keys), 1),
    }
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--messages", type=Path,
                        default=config.RAW_DIR / config.MESSAGES_DEMO_FILENAME)
    parser.add_argument("--sample-rows", type=int, default=None,
                        help="仅抽样 N 行做快速冒烟审计")
    args = parser.parse_args()

    if not args.messages.exists():
        raise SystemExit(
            f"未找到消息表 {args.messages}。请先运行: python -m src.download_data")

    print(f"读取 {args.messages} ...")
    df = load_messages(args.messages, sample_rows=args.sample_rows)
    print(f"读入 {len(df):,} 行，列: {list(df.columns)}")

    summary: dict = {
        "messages_file": str(args.messages),
        "schema": list(pd.read_csv(args.messages, nrows=0).columns),
        "sample_rows": args.sample_rows,
    }
    report = [
        "# DSC 5001 数据审计报告",
        f"- 数据文件: `{args.messages}`",
        f"- 生成时间: {pd.Timestamp.now():%Y-%m-%d %H:%M}",
        f"- 表头（{len(summary['schema'])} 列）: {summary['schema']}",
        "",
    ]

    report.append(audit_time_coverage(df, summary))
    report.append(audit_repeat_customers(df, summary))
    report.append(audit_labels(df, summary))
    report.append(audit_campaigns(df, summary))

    config.AUDIT_REPORT_PATH.write_text("\n".join(report), encoding="utf-8")
    config.AUDIT_SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    print(f"\n审计报告已写入: {config.AUDIT_REPORT_PATH}")
    print(f"审计摘要已写入: {config.AUDIT_SUMMARY_PATH}")
    print("\n===== 关键结论 =====")
    print(f"- bulk email 行数: {summary['time_coverage']['n_bulk_email']:,}")
    print(f"- 可构建历史的行占比(任意email): "
          f"{summary['repeat_customers']['share_rows_with_prior_email_any']:.2%}")
    print(f"- 7天点击率(原始): {summary['labels']['click_rate_7d_raw']:.2%}")
    print(f"- 标签不成熟行占比: {summary['labels']['immature_share']:.2%}")


if __name__ == "__main__":
    main()

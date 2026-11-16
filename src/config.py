"""全局路径与常量配置（DSC 5001 邮件点击预测项目）。

所有脚本统一从这里读取路径与分析常量，避免魔法数字散落在各处。
列名解析优先使用 COLUMN_CANDIDATES 中的候选名，适配数据集实际 schema。
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"

for _d in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 数据源
# ---------------------------------------------------------------------------
KAGGLE_DATASET = "mkechinov/direct-messaging"
KAGGLE_DOWNLOAD_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/mkechinov/direct-messaging"
)
# REES46 官方数据服务器（全量 messages.csv.gz 约 21.5 GB，仅在 demo 历史不足时使用）
REES46_BASE_URL = "https://data.rees46.com/datasets/direct-messaging"
REES46_FULL_MESSAGES_URL = f"{REES46_BASE_URL}/messages.csv.gz"

RAW_ZIP_PATH = RAW_DIR / "direct-messaging.zip"

# 原始文件名（Kaggle 压缩包内）
MESSAGES_DEMO_FILENAME = "messages-demo.csv"
CAMPAIGNS_FILENAME = "campaigns.csv"
HOLIDAYS_FILENAME = "holidays.csv"
FIRST_PURCHASE_FILENAME = "client_first_purchase_date.csv"

# 中间/成品文件名
ANALYSIS_SAMPLE_PATH = INTERIM_DIR / "analysis_sample.parquet"
# 历史特征事件表：客户全部 email 渠道消息（bulk+trigger+transactional）
EMAIL_EVENTS_PATH = INTERIM_DIR / "email_events.parquet"
AUDIT_REPORT_PATH = REPORT_DIR / "audit_report.md"
AUDIT_SUMMARY_PATH = REPORT_DIR / "audit_summary.json"
PREPARE_SUMMARY_PATH = REPORT_DIR / "prepare_summary.json"

# ---------------------------------------------------------------------------
# 分析口径常量（与 proposal 对应）
# ---------------------------------------------------------------------------
CHANNEL_EMAIL = "email"            # 分析仅限邮件渠道
CAMPAIGN_TYPE_BULK = "bulk"        # 仅保留批量促销邮件，排除 trigger / transactional

CLICK_WINDOW_DAYS = 7              # 目标：发送后 7 天内出现首次点击
HISTORY_BUILDUP_DAYS = 30          # 数据起始的 30 天仅用于构建历史特征，不进入评估
DEV_FRACTION = 0.8                 # 按 campaign 首发时间排序，最早约 80% 为开发集
N_EXPANDING_FOLDS = 3              # 开发集内的扩展窗口折数
FOLD_GAP_DAYS = CLICK_WINDOW_DAYS  # 训练结束到评估开始的间隔，覆盖 7 天标签成熟期

# 容量场景（RQ3）：每 campaign 内选中前 10% / 20% / 30% 收件人
CAPACITY_LEVELS = (0.10, 0.20, 0.30)

# LR / RF / HGB 小规模等预算调参网格（最终设置在开发集冻结后进入 holdout）
LR_C_GRID = (0.01, 0.1, 1.0)
RF_MIN_LEAF_GRID = (1, 5, 20)
RF_N_ESTIMATORS = 300
HGB_LR_GRID = (0.05, 0.1, 0.2)   # HistGradientBoosting 的 learning_rate
HGB_MAX_ITER = 300

RANDOM_SEED = 20261105

# ---------------------------------------------------------------------------
# 列名解析候选（以 messages-demo.csv 实际表头为准，2023-12 版 Kaggle 数据）
# 注意：messages 表用 message_type 表征 campaign 类型（bulk/trigger/transactional）；
# campaigns 表的主键列叫 id，需要映射为 campaign_id。
# ---------------------------------------------------------------------------
COLUMN_CANDIDATES: dict[str, tuple[str, ...]] = {
    "message_id": ("message_id", "id"),
    "client_id": ("client_id", "clientId", "user_id", "customer_id"),
    "campaign_id": ("campaign_id", "campaignId", "id"),
    "campaign_type": ("campaign_type", "message_type", "campaignType", "type"),
    "channel": ("channel",),
    "sent_at": ("sent_at", "sentAt", "created_at_sent"),
    "opened_first_time_at": ("opened_first_time_at", "openedFirstTimeAt", "opened_at"),
    "clicked_first_time_at": (
        "clicked_first_time_at",
        "clickedFirstTimeAt",
        "clicked_at",
    ),
    "purchased_at": ("purchased_at", "purchasedAt", "purchase_at"),
    "unsubscribed_at": ("unsubscribed_at", "unsubscribedAt"),
}

TIMESTAMP_COLUMNS = (
    "sent_at",
    "opened_first_time_at",
    "clicked_first_time_at",
    "purchased_at",
    "unsubscribed_at",
)


def resolve_column(df_columns: list[str], key: str) -> str | None:
    """按 COLUMN_CANDIDATES[key] 的候选顺序返回数据框中第一个存在的列名。"""
    for candidate in COLUMN_CANDIDATES.get(key, ()):  # pragma: no cover - 简单工具
        if candidate in df_columns:
            return candidate
    lowered = {c.lower(): c for c in df_columns}
    for candidate in COLUMN_CANDIDATES.get(key, ()):
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    return None

"""数据集下载脚本。

下载 Kaggle 数据集 ``mkechinov/direct-messaging``（REES46 电商多渠道直发消息
2021-2023），其中包含：
  - messages-demo.csv            1000 万条消息的 demo（proposal 首选分析对象）
  - campaigns.csv                campaign 元信息（主题、subject 设计指标等）
  - holidays.csv                 俄罗斯节假日/大促日历
  - client_first_purchase_date.csv  客户首次购买日期

下载方式（按优先级）：
  1. Kaggle 匿名 API（公共数据集可匿名下载，浏览器 UA 即可，无需凭证）；
  2. ``kaggle datasets download`` CLI（若已配置 ~/.kaggle/kaggle.json）；
  3. REES46 官方服务器直链（全量 21.5 GB，仅在 demo 历史覆盖不足时按 proposal 使用）。

用法：
    python -m src.download_data            # 下载 demo 压缩包并解压
    python -m src.download_data --full     # 下载全量 messages.csv.gz（21.5 GB，慎用）
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from src import config

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


def _curl_download(url: str, dest: Path, resume: bool = True) -> bool:
    """用 curl 下载（本机 curl 的 TLS 可正常访问 Kaggle/REES46，比 python SSL 稳定）。"""
    cmd = ["curl", "-sL", "--retry", "5", "--retry-delay", "5", "-A", USER_AGENT]
    if resume and dest.exists():
        cmd += ["-C", "-"]
    cmd += ["-o", str(dest), url]
    print(f"下载: {url}\n  -> {dest}")
    result = subprocess.run(cmd)
    return result.returncode == 0 and dest.exists() and dest.stat().st_size > 0


def download_kaggle_zip(force: bool = False) -> Path:
    """下载 Kaggle demo 数据集 zip 到 data/raw/ 并返回路径。"""
    dest = config.RAW_ZIP_PATH
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"已存在 {dest}（{dest.stat().st_size / 1e6:.1f} MB），跳过下载。")
        return dest

    print("尝试 Kaggle 匿名下载接口 ...")
    ok = _curl_download(config.KAGGLE_DOWNLOAD_URL, dest)
    if not ok or not zipfile.is_zipfile(dest):
        print("匿名接口失败，回退到 kaggle CLI（需要 ~/.kaggle/kaggle.json）...")
        try:
            subprocess.run(
                ["kaggle", "datasets", "download", "-d", config.KAGGLE_DATASET,
                 "-p", str(config.RAW_DIR), "-o"],
                check=True,
            )
            zipped = config.RAW_DIR / "direct-messaging.zip"
            if zipped.exists():
                dest = zipped
                ok = True
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            print(f"kaggle CLI 也失败: {exc}")
            print("请到 https://www.kaggle.com/settings 开启 API 并放置 kaggle.json，"
                  "或手动下载数据集解压到 data/raw/。")
            sys.exit(1)
    return dest


def download_full_archive() -> Path:
    """下载 REES46 全量 messages.csv.gz（约 21.5 GB，仅 demo 不足时使用）。"""
    dest = config.RAW_DIR / "messages.csv.gz"
    if not _curl_download(config.REES46_FULL_MESSAGES_URL, dest):
        sys.exit("全量归档下载失败。")
    return dest


def download_rees46_supplements() -> None:
    """从 REES46 服务器补齐 campaigns/holidays 表（Kaggle 包缺失时的备用来源）。"""
    for name in (config.CAMPAIGNS_FILENAME, config.HOLIDAYS_FILENAME):
        dest = config.RAW_DIR / name
        if dest.exists() and dest.stat().st_size > 0:
            continue
        _curl_download(f"{config.REES46_BASE_URL}/{name}", dest)


def extract_zip(zip_path: Path) -> list[Path]:
    """解压 zip 到 data/raw/，返回解压出的 csv 路径列表。"""
    if not zipfile.is_zipfile(zip_path):
        sys.exit(f"{zip_path} 不是有效的 zip 文件（下载可能不完整），请删除后重试。")
    print("解压中 ...")
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.endswith(".csv")]
        zf.extractall(config.RAW_DIR)
    extracted = [config.RAW_DIR / m for m in members]
    for p in extracted:
        print(f"  解压: {p.name}（{p.stat().st_size / 1e6:.1f} MB）")
    return extracted


def verify_raw_files() -> dict[str, Path]:
    """确认原始文件齐全并返回路径字典；缺失的文件先尝试 REES46 补齐。"""
    paths = {
        "messages": config.RAW_DIR / config.MESSAGES_DEMO_FILENAME,
        "campaigns": config.RAW_DIR / config.CAMPAIGNS_FILENAME,
        "holidays": config.RAW_DIR / config.HOLIDAYS_FILENAME,
        "first_purchase": config.RAW_DIR / config.FIRST_PURCHASE_FILENAME,
    }
    if not paths["campaigns"].exists() or not paths["holidays"].exists():
        download_rees46_supplements()
    missing = {k: v for k, v in paths.items() if not v.exists()}
    if "messages" in missing:
        print(f"[缺失] messages 表: {missing['messages']}")
    for k, v in paths.items():
        state = "OK" if v.exists() else "缺失"
        print(f"  [{state}] {k}: {v}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true",
                        help="下载全量 messages.csv.gz（21.5 GB）")
    parser.add_argument("--force", action="store_true", help="重新下载已有文件")
    args = parser.parse_args()

    if args.full:
        download_full_archive()
        return

    zip_path = download_kaggle_zip(force=args.force)
    extract_zip(zip_path)
    verify_raw_files()
    print("\n数据准备完成。下一步: python -m src.audit_data")


if __name__ == "__main__":
    main()

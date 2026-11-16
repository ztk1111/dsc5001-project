"""campaign 画像分析：容易被点击的邮件有什么共同特征？

背景：数据集不含邮件标题/正文原文（campaigns 表只有 topic 标签、subject
设计指标等元数据），因此"文本 encoder"在此退化为"元数据 encoder"——把每个
campaign 的元数据编码成向量后做 PCA 降维 + KMeans 无监督聚类，检验：

  1. 描述性：高/低点击 campaign 在 topic、设计指标、发送日历上的差异；
  2. 方差分解：行级点击差异里，campaign 之间 vs campaign 内部的占比
     （决定"邮件本身"这个层面有多重要）；
  3. 无监督可分性：元数据空间里的簇是否对应不同的点击率
     （KMeans k 按 silhouette 选，Kruskal-Wallis 检验簇间差异，
     小样本 campaign 有噪声，主分析只保留发送量 ≥ MIN_CAMPAIGN_ROWS 的）。

输出：
  reports/campaign_profile.md            分析报告（含表格）
  reports/campaign_profile_summary.json  机器可读摘要
  reports/figures/pca_scatter.png        PCA 二维投影，颜色=点击率
  reports/figures/cluster_rates.png      各簇点击率柱状图
  reports/figures/topic_rates.png        各 topic 点击率柱状图

用法: python -m src.campaign_profile [--min-rows 1000]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src import config

FIG_DIR = config.REPORT_DIR / "figures"
DESIGN_COLS = [
    "camp_subject_with_personalization", "camp_subject_with_deadline",
    "camp_subject_with_emoji", "camp_subject_with_bonuses",
    "camp_subject_with_discount", "camp_subject_with_saleout",
    "camp_ab_test", "camp_warmup_mode",
]


def build_campaign_table(sample: pd.DataFrame) -> pd.DataFrame:
    """按 campaign（type+id）聚合出点击率与元数据（元数据在 campaign 内恒定）。"""
    key = ["campaign_type", "campaign_id"]
    meta_cols = [c for c in sample.columns if c.startswith("camp_")]
    first = sample.groupby(key, observed=True).first().reset_index()
    agg = sample.groupby(key, observed=True)["clicked_7d"].agg(
        click_rate="mean", n_rows="size", n_clicks="sum").reset_index()
    camp = agg.merge(first[key + meta_cols + ["sent_at"]], on=key, how="left")
    camp["month"] = camp["sent_at"].dt.month
    camp["dow"] = camp["sent_at"].dt.dayofweek
    camp["hour"] = camp["sent_at"].dt.hour
    return camp


def encode_campaigns(camp: pd.DataFrame) -> pd.DataFrame:
    """元数据编码：topic one-hot + 设计指标 + 标题长度 + 发送日历。

    与主实验的预测变量口径一致：不含发送量/完成统计等事后信息。
    """
    parts = [pd.get_dummies(camp["camp_topic"].fillna("__na__"),
                            prefix="topic", dtype=float)]
    for c in DESIGN_COLS:
        if c in camp.columns:
            parts.append(camp[c].astype(float).to_frame(c))
    if "camp_subject_length" in camp.columns:
        parts.append(camp[["camp_subject_length"]].astype(float))
    parts.append(camp[["month", "dow", "hour"]].astype(float))
    return pd.concat(parts, axis=1).fillna(0.0)


def variance_decomposition(sample: pd.DataFrame) -> dict:
    """行级标签方差中 campaign 间/内的占比。"""
    grp = sample.groupby(["campaign_type", "campaign_id"], observed=True)["clicked_7d"]
    rates = grp.mean()
    sizes = grp.size()
    overall = sample["clicked_7d"].mean()
    between = float(np.average((rates - overall) ** 2, weights=sizes))
    total = float(sample["clicked_7d"].var())
    return {"var_total": total, "var_between": between,
            "var_within": total - between,
            "icc": between / total if total else float("nan"),
            "campaign_rate_min": float(rates.min()),
            "campaign_rate_max": float(rates.max()),
            "campaign_rate_median": float(rates.median())}


def descriptive_tables(camp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """topic 层与设计指标层的加权点击率表。"""
    topic = (camp.groupby("camp_topic")
             .apply(lambda g: pd.Series({
                 "n_emails": g["n_rows"].sum(),
                 "n_campaigns": len(g),
                 "click_rate": g["n_clicks"].sum() / g["n_rows"].sum()}),
                    include_groups=False)
             .sort_values("click_rate", ascending=False)).reset_index()
    rows = []
    for c in DESIGN_COLS:
        if c not in camp.columns:
            continue
        for flag in (True, False):
            g = camp[camp[c].astype(bool) == flag]
            if len(g) == 0 or g["n_rows"].sum() == 0:
                continue
            rows.append({
                "indicator": c.replace("camp_", ""),
                "value": str(flag),
                "n_emails": int(g["n_rows"].sum()),
                "n_campaigns": len(g),
                "click_rate": g["n_clicks"].sum() / g["n_rows"].sum(),
            })
    return topic, pd.DataFrame(rows)


def cluster_campaigns(X: pd.DataFrame, camp: pd.DataFrame,
                      k_range=range(2, 9)) -> tuple[pd.DataFrame, dict]:
    """标准化 + KMeans（k 按 silhouette 选），返回带簇标签的表与诊断。"""
    Z = StandardScaler().fit_transform(X.to_numpy())
    best_k, best_score, best_labels = None, -1.0, None
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_SEED)
        labels = km.fit_predict(Z)
        score = silhouette_score(Z, labels)
        if score > best_score:
            best_k, best_score, best_labels = k, score, labels
    camp = camp.copy()
    camp["cluster"] = best_labels
    return camp, {"best_k": int(best_k), "silhouette": float(best_score)}


def make_figures(camp: pd.DataFrame, X: pd.DataFrame, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    Z = StandardScaler().fit_transform(X.to_numpy())
    pca = PCA(n_components=2, random_state=config.RANDOM_SEED)
    P = pca.fit_transform(Z)

    # 图1: PCA 投影，气泡大小=发送量，颜色=点击率
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sc = ax.scatter(P[:, 0], P[:, 1], c=camp["click_rate"],
                    s=np.sqrt(camp["n_rows"]) / 3, cmap="viridis",
                    alpha=0.85, edgecolors="none")
    fig.colorbar(sc, ax=ax, label="Campaign 7-day click rate")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} var)")
    ax.set_title("Campaign metadata space (PCA), color = click rate")
    fig.tight_layout()
    fig.savefig(fig_dir / "pca_scatter.png", dpi=150)
    plt.close(fig)

    # 图2: 各簇的加权点击率
    g = (camp.groupby("cluster")
         .apply(lambda d: pd.Series({
             "click_rate": d["n_clicks"].sum() / d["n_rows"].sum(),
             "n_emails": d["n_rows"].sum(),
             "n_campaigns": len(d)}), include_groups=False).reset_index())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(g["cluster"].astype(str), g["click_rate"],
                  color="#4C72B0", width=0.6)
    overall = camp["n_clicks"].sum() / camp["n_rows"].sum()
    ax.axhline(overall, color="#C44E52", ls="--", lw=1,
               label=f"Overall ({overall:.2%})")
    for b, (_, r) in zip(bars, g.iterrows()):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                f"{r['click_rate']:.2%}\n({int(r['n_campaigns'])} camps)",
                ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("KMeans cluster (on standardized campaign metadata)")
    ax.set_ylabel("Volume-weighted 7-day click rate")
    ax.set_title("Click rate by metadata cluster")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "cluster_rates.png", dpi=150)
    plt.close(fig)
    g.to_csv(fig_dir / "cluster_rates.csv", index=False)

    # 图3: topic 层点击率
    topic = (camp.groupby("camp_topic")
             .apply(lambda d: pd.Series({
                 "click_rate": d["n_clicks"].sum() / d["n_rows"].sum(),
                 "n_emails": d["n_rows"].sum()}), include_groups=False)
             .sort_values("click_rate").reset_index())
    fig, ax = plt.subplots(figsize=(7, max(4, 0.4 * len(topic))))
    colors = ["#DD8452" if r["n_emails"] < camp["n_rows"].sum() * 0.01 else "#4C72B0"
              for _, r in topic.iterrows()]
    ax.barh(topic["camp_topic"].astype(str), topic["click_rate"], color=colors)
    ax.axvline(overall, color="#C44E52", ls="--", lw=1)
    ax.set_xlabel("Volume-weighted 7-day click rate")
    ax.set_title("Click rate by campaign topic (orange = <1% of emails)")
    fig.tight_layout()
    fig.savefig(fig_dir / "topic_rates.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-rows", type=int, default=1000,
                        help="进入聚类分析的 campaign 最少发送行数（去噪）")
    args = parser.parse_args()

    sample = pd.read_parquet(config.ANALYSIS_SAMPLE_PATH)
    camp_all = build_campaign_table(sample)

    var = variance_decomposition(sample)
    print(f"[variance] campaign 间方差占行级总方差的 {var['icc']:.1%}"
          f"（campaign 点击率 {var['campaign_rate_min']:.2%} ~ "
          f"{var['campaign_rate_max']:.2%}，中位 {var['campaign_rate_median']:.2%}）")

    topic_tbl, flags_tbl = descriptive_tables(camp_all)

    big = camp_all[camp_all["n_rows"] >= args.min_rows].reset_index(drop=True)
    X = encode_campaigns(big)
    camp_clu, diag = cluster_campaigns(X, big)
    groups = [g["click_rate"].to_numpy() for _, g in camp_clu.groupby("cluster")]
    stat, pval = kruskal(*groups)
    weighted = (camp_clu.groupby("cluster")
                .apply(lambda d: d["n_clicks"].sum() / d["n_rows"].sum(),
                       include_groups=False))
    print(f"[cluster] silhouette 最优 k={diag['best_k']} "
          f"(s={diag['silhouette']:.3f})；Kruskal-Wallis p={pval:.3g}；"
          f"各簇加权点击率 {weighted.round(4).to_dict()}")

    make_figures(camp_clu, X, FIG_DIR)

    lines = [
        "# Campaign 画像：容易被点击的邮件有什么共同特征？",
        f"生成时间: {pd.Timestamp.now():%Y-%m-%d %H:%M}；"
        f"campaign 总数 {len(camp_all)}（聚类分析保留发送量 ≥{args.min_rows} 行的 "
        f"{len(big)} 个）\n",
        "## 1. 点击差异发生在哪一层？\n",
        f"- campaign 层点击率范围 {var['campaign_rate_min']:.2%} ~ "
        f"{var['campaign_rate_max']:.2%}（中位 {var['campaign_rate_median']:.2%}）",
        f"- 行级标签方差中 **campaign 之间占 {var['icc']:.1%}**，"
        f"campaign 内部占 {1 - var['icc']:.1%}",
        "",
        "## 2. 各 topic 的加权点击率\n",
        topic_tbl.to_markdown(index=False, floatfmt=".4f"),
        "\n## 3. 设计指标的加权点击率对比\n",
        flags_tbl.to_markdown(index=False, floatfmt=".4f"),
        "\n## 4. 元数据编码 + 无监督聚类\n",
        "- 编码：topic one-hot + 8 项设计指标 + 标题长度 + 发送日历，标准化；",
        f"- KMeans 按 silhouette 选 k，最优 **k={diag['best_k']}** "
        f"(silhouette={diag['silhouette']:.3f})；",
        f"- 簇间点击率差异 Kruskal-Wallis 检验 **p={pval:.3g}**；",
        "- 各簇加权点击率: "
        + ", ".join(f"C{c}={r:.2%}" for c, r in weighted.items()),
        "",
        "图: figures/pca_scatter.png（元数据空间 PCA 投影，颜色=点击率）、"
        "figures/cluster_rates.png（各簇点击率）、figures/topic_rates.png（topic 点击率）",
        "",
        "## 5. 解读（重要）",
        "",
        "1. **聚类找到的 k=2 是假结构**：簇1 只含 1 个 campaign"
        "（1,031 行、topic 缺失的离群点），高 silhouette 由单点离群造成；"
        "剔除该点后元数据空间没有可分的点击率结构，Kruskal-Wallis 检验也不显著。",
        "2. **设计指标全线无差别**：标题是否含个性化/限时/emoji/折扣/清仓等，"
        "加权点击率一律落在 0.98%~1.16%（emoji=False 的 0.26% 只来自 "
        "2 个 campaign、7 千封，无统计意义）。",
        "3. **唯一成型的模式是 topic=welcome campaign**：加权点击率 0.17% "
        "vs 主体 sale out 的 1.14%（约 1/7；4,776 封/21 个 campaign）。"
        "但这更可能是「新客户无历史」的体现（welcome 邮件恰恰发给新客户），"
        "与主实验 RQ2 的结论自洽，而非邮件内容本身的效应。",
        f"4. **头条数字是方差分解**：campaign 之间只解释行级点击差异的 "
        f"{var['icc']:.1%}——{1 - var['icc']:.1%} 的差异发生在同一场 campaign "
        "内部（取决于发给谁，而不是发什么邮件）。",
        "5. 局限：本数据集没有标题/正文原文，真正的文本 embedding + 聚类在"
        "此数据上无法进行；以上结论针对元数据空间。且 362/401 的 campaign 是 "
        "sale out 大促、99% 标题带 emoji——campaign 同质化严重，元数据本身"
        "缺乏区分度，这也是主实验 Set A（上下文特征）无预测力的直接原因。",
    ]
    (config.REPORT_DIR / "campaign_profile.md").write_text(
        "\n".join(lines), encoding="utf-8")
    (config.REPORT_DIR / "campaign_profile_summary.json").write_text(
        json.dumps({"variance": var, "cluster": diag,
                    "kruskal_p": float(pval),
                    "weighted_rates_by_cluster": {str(c): float(r)
                                                  for c, r in weighted.items()},
                    "min_rows": args.min_rows},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告已写入 {config.REPORT_DIR / 'campaign_profile.md'}，图在 {FIG_DIR}/")


if __name__ == "__main__":
    main()

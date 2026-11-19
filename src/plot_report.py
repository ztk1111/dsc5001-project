"""从已生成的实验 CSV 重绘提交报告图，不下载数据或重新训练。"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from src import config


STYLES = [
    ("#116B70", "o"), ("#274C83", "s"), ("#AD520F", "^"),
    ("#703B83", "D"), ("#5F6772", "x"),
]


def plot_ap_gain(output) -> None:
    results = pd.read_csv(config.REPORT_DIR / "results_rq2_all_paired.csv")
    order = ["fold1", "fold2", "fold3", "holdout"]
    gains = results[results["metric"].eq("ap")].pivot(
        index="fold", columns="algorithm", values="diff_b_minus_a").loc[order]

    figure, axes = plt.subplots(figsize=(8, 4.4), layout="constrained")
    for (key, label), (color, marker) in zip(
        [("lr", "Logistic regression"), ("rf", "Random forest"), ("hgb", "HGB")], STYLES
    ):
        axes.plot(range(len(order)), gains[key], marker=marker, color=color, label=label)
    axes.axhline(0, color="#5F6772", linewidth=1)
    axes.axvline(2.5, color="#9CA3AF", linewidth=1, linestyle=":")
    axes.set_xticks(range(len(order)), ["Dev fold 1", "Dev fold 2", "Dev fold 3", "Holdout"])
    axes.set_ylabel("AP gain (Set B minus Set A)")
    axes.set_title("Customer history improves AP across time splits", loc="left", weight="bold")
    axes.legend(frameon=False, loc="center left", bbox_to_anchor=(0, 0.22))
    axes.grid(axis="y", alpha=0.2)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_capacity(output) -> None:
    key = ["campaign_type", "campaign_id", "capacity"]
    v1 = pd.read_csv(config.REPORT_DIR / "results_rq3_per_campaign.csv")
    v1 = v1.loc[v1["model"].eq("RF-B")].set_index(key).sort_index()
    if not v1.index.is_unique:
        raise ValueError("RF-B 包含重复的活动–容量记录")
    v2 = pd.read_csv(config.REPORT_DIR / "results_v2_per_campaign.csv")
    matched = ["n_campaign", "k", "n_clicks_campaign"]
    results = [v1.reset_index()]
    for _, group in v2.groupby("model"):
        pd.testing.assert_frame_equal(
            v1[matched], group.set_index(key)[matched].sort_index())
        results.append(group)
    selected = pd.concat(results, ignore_index=True)
    selected["hits"] = (selected["k"] * selected["precision_at_k"]).round()
    totals = selected.groupby(["capacity", "model"])[["hits", "n_clicks_campaign"]].sum()
    coverage = (totals["hits"] / totals["n_clicks_campaign"]).unstack()
    random = v1.assign(expected=v1["k"] * v1["random_precision"])
    random_totals = random.groupby(level="capacity")[["expected", "n_clicks_campaign"]].sum()
    coverage["Random"] = random_totals["expected"] / random_totals["n_clicks_campaign"]

    figure, (overview, detail) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained",
                                              sharex=True)
    for model, (color, marker) in zip(("Rule", "RF-B", "Pool", "GRU", "Random"), STYLES):
        style = ":" if model == "Random" else "-"
        overview.plot(coverage.index, coverage[model], color=color, marker=marker,
                      linestyle=style, label="Random (expected)" if model == "Random" else model)
        if model != "Random":
            detail.plot(coverage.index, 100 * (coverage[model] - coverage["Rule"]),
                        color=color, marker=marker, linestyle=style)
    overview.set_title("A. Overall click coverage", loc="left", weight="bold")
    overview.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    overview.set_ylim(0, 1)
    overview.set_ylabel("Share of all observed clicks")
    overview.legend(frameon=False, loc="upper left", fontsize=8)
    detail.set_title("B. Difference from the simple rule", loc="left", weight="bold")
    detail.set_ylabel("Coverage difference (percentage points)")
    detail.axhline(0, color="#5F6772", linewidth=1, zorder=0)
    for axes in (overview, detail):
        axes.set_xticks(coverage.index, [f"{value:.0%}" for value in coverage.index])
        axes.set_xlabel("Capacity per campaign")
        axes.grid(axis="y", alpha=0.2)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    figures = config.REPORT_DIR / "figures"
    figures.mkdir(exist_ok=True)
    plot_ap_gain(figures / "report_ap_gain.png")
    plot_capacity(figures / "report_click_coverage.png")


if __name__ == "__main__":
    main()

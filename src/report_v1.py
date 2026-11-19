"""从当前 V1 实验产物生成 proposal 的配对区间和 LR 解释表。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.evaluate import aggregate_selection, paired_differences, paired_selection_gaps
from src.features import build_features, campaign_first_send
from src.models import build_model
from src.run_experiments import load_inputs
from src.split import make_temporal_splits


def main() -> None:
    reports = config.REPORT_DIR
    sample, events = load_inputs(None)
    eligible, splits = make_temporal_splits(sample)
    hold = splits["holdout"]
    held = eligible.iloc[hold.valid]
    keys = ["campaign_type", "campaign_id"]
    expected = held.groupby(keys, observed=True)["clicked_7d"].agg(
        n_campaign="size", n_clicks_campaign="sum")
    per = pd.read_csv(reports / "results_rq3_per_campaign.csv")
    saved = per[keys + list(expected.columns)].drop_duplicates().set_index(keys)
    pd.testing.assert_frame_equal(saved.sort_index(), expected.sort_index(), check_dtype=False)
    models = set(per["model"])
    contrasts = [(model, model[:-1] + "A") for model in sorted(models)
                 if model.endswith("-B") and model[:-1] + "A" in models]
    per = pd.concat([per, per[per["model"] == sorted(models)[0]].assign(
        model="Random", precision_at_k=lambda frame: frame["random_precision"])])
    gaps = paired_selection_gaps(
        per, campaign_first_send(events),
        contrasts + [(high, "Random") for high, _ in contrasts])
    gaps.to_csv(reports / "results_rq3_gap_bootstrap.csv", index=False)
    summary = pd.concat([aggregate_selection(group).assign(model=model)
                         for model, group in per[per["model"] != "Random"].groupby("model")])
    random = per[per["model"] == "Random"].copy()
    random["expected_hits"] = random["k"] * random["random_precision"]
    random = random.groupby("capacity").agg(
        n_selected=("k", "sum"), expected_clicks=("expected_hits", "sum"),
        total_clicks=("n_clicks_campaign", "sum")).reset_index()
    random["expected_precision"] = random["expected_clicks"] / random["n_selected"]
    random["expected_coverage"] = random["expected_clicks"] / random["total_clicks"]
    summary.to_csv(reports / "results_rq3_selection_counts.csv", index=False)
    folds = pd.read_csv(reports / "results_fold_metrics.csv")
    paired = pd.concat([paired_differences(folds, metric).assign(metric=metric)
                        for metric in ("ap", "brier")])
    paired.to_csv(reports / "results_rq2_all_paired.csv", index=False)

    _, features, metadata = build_features(sample, events)
    fit = eligible.iloc[hold.train]
    design = features.iloc[fit["_sample_pos"].to_numpy()].dropna(axis=1, how="all")
    final = pd.read_csv(reports / "results_holdout_metrics.csv")
    chosen = final.loc[final["model"].eq("LR-B"), "param"].item()
    lr = build_model("lr", chosen, design).fit(design, fit["clicked_7d"])
    names = lr["prep"].get_feature_names_out()
    coefs = pd.DataFrame({"feature": names, "coefficient": lr["clf"].coef_[0]})
    coefs["odds_ratio"] = np.exp(coefs["coefficient"])
    coefs.to_csv(reports / "results_lr_coefficients.csv", index=False)
    history = coefs[coefs["feature"].str.removeprefix("num__")
                    .isin(metadata["set_b_extra_columns"])]
    sections = [
        "# V1 稳健性、容量与解释补充", "## 活动等权精度差",
        "区间为按活动首发所在周做配对 bootstrap 的近似 95% 区间。跨周重复客户与有限时间块仍限制推断。",
        gaps.to_markdown(index=False, floatfmt=".5f"), "## 同容量随机选择的汇总期望",
        random.to_markdown(index=False, floatfmt=".5f"), "## LR 历史特征系数",
        "连续特征系数对应训练集一标准差变化。系数是控制其他输入后的关联，不是因果效应；相关特征可能分摊影响。",
        history.to_markdown(index=False, floatfmt=".4f"),
    ]
    (reports / "v1_robustness.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

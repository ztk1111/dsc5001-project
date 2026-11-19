"""Supplemental checks for the 10-page main report; no new model or tuning."""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import config
from src.evaluate import selection_metrics_per_campaign
from src.features import build_features, campaign_cutoffs, campaign_first_send
from src.models import build_model
from src.run_experiments import load_inputs
from src.split import make_temporal_splits


def ap_interval(y, score, blocks, draws):
    order = np.argsort(-score, kind="stable")
    ordered_y = y[order]
    ordered_blocks = blocks[order]
    ends = np.r_[np.flatnonzero(np.diff(score[order])), len(y) - 1]
    estimate = []
    for counts in draws:
        weight = counts[ordered_blocks]
        positives = np.cumsum(ordered_y * weight)[ends]
        total = np.cumsum(weight)[ends]
        if positives[-1] == 0:
            continue
        precision = np.divide(positives, total, out=np.zeros(len(ends)), where=total > 0)
        estimate.append(np.dot(np.diff(positives, prepend=0), precision) / positives[-1])
    return np.quantile(estimate, [.025, .975]).tolist()


def main():
    sample, events = load_inputs(None)
    features_a, features_b, _ = build_features(sample, events)
    rows, splits = make_temporal_splits(sample)
    split = splits["holdout"]
    train = rows.iloc[split.train]
    held = rows.iloc[split.valid].copy()
    held["start"] = campaign_cutoffs(held, events)
    y = held["clicked_7d"].to_numpy()
    blocks, weeks = pd.factorize(held["start"].dt.to_period("W-SUN"))
    rng = np.random.default_rng(config.RANDOM_SEED)
    draws = rng.multinomial(len(weeks), np.full(len(weeks), 1 / len(weeks)), size=1000)
    published = pd.read_csv(config.REPORT_DIR / "results_holdout_metrics.csv").set_index("model")
    folds = pd.read_csv(config.REPORT_DIR / "results_fold_metrics.csv")
    output = {"metrics": [], "weeks": len(weeks)}
    scores = {}
    for name in ["constant", "LR-A", "LR-B", "RF-B", "HGB-B"]:
        start = time.perf_counter()
        if name == "constant":
            score = np.full(len(held), train["clicked_7d"].mean())
        else:
            features = features_a if name.endswith("-A") else features_b
            design = features.iloc[train["_sample_pos"]].dropna(axis=1, how="all")
            test = features.iloc[held["_sample_pos"]][design.columns]
            pipe = build_model(name.split("-")[0].lower(), published.loc[name, "param"], design)
            pipe.fit(design, train["clicked_7d"])
            if name == "LR-B":
                linear, linear_test = pipe, test
            score = pipe.predict_proba(test)[:, 1]
        elapsed = time.perf_counter() - start
        point = average_precision_score(y, score)
        np.testing.assert_allclose(point, published.loc[name, "ap"], rtol=1e-5)
        scores[name] = score
        validation = folds.loc[folds.model.eq(name) & folds.fold.str.startswith("fold"), "ap"]
        if name == "constant":
            validation = pd.Series([rows.iloc[index.valid].clicked_7d.mean()
                                    for key, index in splits.items() if key.startswith("fold")])
        print(name, point, elapsed, flush=True)
        output["metrics"].append([name, validation.mean(), validation.std(),
                                  point, ap_interval(y, score, blocks, draws), elapsed])

    prior = features_b.iloc[train["_sample_pos"]]["hist_click_count"]
    cohorts = pd.cut(prior, [-1, 0, 2, np.inf], labels=["0", "1-2", "3+"])
    output["eda_history"] = (train.assign(prior=cohorts.to_numpy())
                              .groupby("prior")["clicked_7d"].agg(["mean", "size"])
                              .reindex(["0", "1-2", "3+"]).to_dict(orient="index"))
    output["eda_rate"] = {"Development": float(train.clicked_7d.mean()),
                          "Holdout": float(held.clicked_7d.mean())}
    baseline = average_precision_score(y, scores["LR-B"])
    families = {
        "Click history": ["hist_click_count", "hist_click_rate"],
        "Open history": ["hist_open_count", "hist_open_rate"],
        "Contact history": ["hist_emails_total", "hist_emails_30d", "days_since_last_email",
                            "no_history_flag"],
    }
    output["importance"] = {}
    for family, columns in families.items():
        drops = []
        for repeat in range(4):
            permuted = linear_test.copy()
            permuted[columns] = linear_test[columns].iloc[rng.permutation(len(y))].to_numpy()
            drops.append(baseline - average_precision_score(y, linear.predict_proba(permuted)[:, 1]))
        output["importance"][family] = float(np.mean(drops))
    output["response"] = []
    observed = linear_test["hist_open_rate"].dropna()
    for value in np.unique(np.r_[0, observed.quantile([.25, .5, .75, .9]).to_numpy()]):
        scenario = linear_test.assign(hist_open_rate=value)
        output["response"].append([float(value), float(linear.predict_proba(scenario)[:, 1].mean())])

    held["score"] = scores["RF-B"]
    per = selection_metrics_per_campaign(held, "score").query("capacity == 0.1")
    starts = campaign_first_send(events)
    per = per.join(starts, on=["campaign_type", "campaign_id"]).sort_values("cutoff")
    per["hit"] = (per.k * per.precision_at_k).round()
    per["random_hit"] = per.k * per.random_precision
    output["robustness"] = {}
    for label, subset in [("All campaigns", per), ("Earlier half", per.iloc[:len(per)//2]),
                          ("Later half", per.iloc[len(per)//2:]),
                          ("Campaigns with at least 100 recipients", per[per.n_campaign.ge(100)])]:
        output["robustness"][label] = [len(subset), int(subset.hit.sum()),
                                        float(subset.random_hit.sum()), int(subset.k.sum())]
    (config.REPORT_DIR / "course_checks.json").write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

"""主实验驱动：RQ1（预测质量）/ RQ2（特征价值）/ RQ3（容量约束选择）。

流程：
  1. 读入 prepare_data 的分析样本与 email 事件表，构建 Set A / Set B 特征；
  2. make_temporal_splits 得到 3 个扩展折 + holdout（campaign 完整、时序分离、
     7 天标签成熟 gap）；
  3. 等预算小网格调参：以 3 折 × Sets A/B 的平均验证 AP 为每个算法选一个设置
     （单一设置，保证 RQ2 特征对比受控）；
  4. RQ1：fold 级与 holdout 级的 AP / ROC-AUC / Brier，含常数基线对照；
  5. RQ2：Set B − Set A 的成对差（AP / Brier），按算法汇总跨折稳定性；
  6. RQ3：holdout 上逐 campaign 的 Precision@10/20/30%、Lift、Coverage，
     与同批收件人随机选择（期望精度 = campaign 点击率）对照。

算法：lr（逻辑回归）/ rf（随机森林）/ hgb（梯度提升树），可用 --algorithms
选择子集；--decay-half-life 启用时间衰减训练权重（应对流行率随时间漂移）；
--out-suffix 给结果文件加后缀，避免对比实验互相覆盖。

输出（reports/）：
  tuning_results.csv / results_fold_metrics.csv / results_holdout_metrics.csv
  results_rq2_paired.csv / results_rq3_per_campaign.csv / results_rq3_summary.csv
  experiment_report.md

用法：
    python -m src.run_experiments                          # 全部算法，等权
    python -m src.run_experiments --algorithms hgb         # 只跑梯度提升树
    python -m src.run_experiments --decay-half-life 90 --out-suffix _decay
    python -m src.run_experiments --sample-rows 200000     # 快速冒烟（非正式结果）
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src import config
from src.evaluate import (aggregate_selection, classification_metrics,
                          paired_differences, selection_metrics_per_campaign)
from src.features import build_features
from src.models import PARAM_GRIDS, ConstantBaseline, build_model
from src.split import describe_splits, make_temporal_splits


def load_inputs(sample_rows: int | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """读取分析样本与事件表；冒烟模式下按 campaign 键同步抽样。"""
    sample = pd.read_parquet(config.ANALYSIS_SAMPLE_PATH)
    events = pd.read_parquet(config.EMAIL_EVENTS_PATH)
    if sample_rows and sample_rows < len(sample):
        # 抽样仅用于流程冒烟：按行抽样、固定种子，不依赖结果变量
        sample = sample.sample(n=sample_rows,
                               random_state=config.RANDOM_SEED).reset_index(drop=True)
        keep = sample[["campaign_type", "campaign_id"]].drop_duplicates()
        events = events.merge(keep, on=["campaign_type", "campaign_id"], how="inner")
        print(f"[load] 冒烟抽样: 样本 {len(sample):,} 行，事件表 {len(events):,} 行")
    return sample, events


def time_decay_weights(sent_at: pd.Series, half_life_days: float) -> np.ndarray:
    """指数半衰期权重：以训练集内最晚发送时间为基准，越早权重越低。"""
    age_days = (sent_at.max() - sent_at).dt.total_seconds() / 86400.0
    return np.power(0.5, age_days.to_numpy() / half_life_days)


def fit_score(algorithm: str, param: float, X_tr, y_tr, X_va,
              sample_weight: np.ndarray | None = None) -> np.ndarray:
    """训练一个 (算法, 超参) 管道并返回验证集正类概率。

    训练前丢弃训练集内整列缺失的列（该列对本次训练无信息；且全空列会让
    HistGradientBoosting 崩溃），预测时用同一列子集。
    """
    keep = [c for c in X_tr.columns if not X_tr[c].isna().all()]
    X_tr, X_va = X_tr[keep], X_va[keep]
    pipe = build_model(algorithm, param, X_tr)
    fit_kw = {"clf__sample_weight": sample_weight} if sample_weight is not None else {}
    pipe.fit(X_tr, y_tr, **fit_kw)
    return pipe.predict_proba(X_va)[:, 1]


def run_tuning(X_sets: dict[str, pd.DataFrame], y: pd.Series,
               splits: dict, grids: dict[str, list],
               train_sent: pd.Series,
               decay_half_life: float | None) -> tuple[pd.DataFrame, dict[str, float]]:
    """等预算网格搜索：每算法按 3 折 × 2 特征集的平均验证 AP 选一个设置。"""
    rows = []
    fold_names = [k for k in splits if k.startswith("fold")]
    for algorithm, grid in grids.items():
        for param in grid:
            for fold_name in fold_names:
                sp = splits[fold_name]
                if len(sp.train) == 0 or len(sp.valid) == 0:
                    if param == grid[0]:  # 每折只提示一次
                        print(f"  [tune] 跳过 {fold_name}"
                              f"（train={len(sp.train)}, valid={len(sp.valid)} 行；"
                              f"数据时间跨度不足时的正常表现）")
                    continue
                w = (time_decay_weights(train_sent.iloc[sp.train], decay_half_life)
                     if decay_half_life else None)
                for set_name, X in X_sets.items():
                    t0 = time.time()
                    score = fit_score(algorithm, param,
                                      X.iloc[sp.train], y.iloc[sp.train],
                                      X.iloc[sp.valid], sample_weight=w)
                    m = classification_metrics(y.iloc[sp.valid].to_numpy(), score)
                    rows.append({"algorithm": algorithm, "param": param,
                                 "fold": fold_name, "feature_set": set_name,
                                 "model": f"{algorithm.upper()}-{set_name}",
                                 **{k: m[k] for k in ("ap", "roc_auc", "brier")}})
                    print(f"  [tune] {algorithm.upper()} param={param} {fold_name} "
                          f"Set{set_name} AP={m['ap']:.4f} ({time.time() - t0:.0f}s)")
    tuning = pd.DataFrame(rows)
    if tuning.empty:
        raise SystemExit("[tune] 没有任何可用折（train/valid 均非空），请检查数据时间覆盖。")
    best = (tuning.groupby(["algorithm", "param"])["ap"].mean()
            .rename("mean_ap").reset_index()
            .sort_values(["algorithm", "mean_ap"], ascending=[True, False])
            .groupby("algorithm").head(1))
    chosen = {r.algorithm: r.param for r in best.itertuples()}
    print(f"[tune] 选定超参: {chosen}")
    return tuning, chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-rows", type=int, default=None,
                        help="抽样行数（冒烟测试用；正式实验不要设置）")
    parser.add_argument("--buildup-days", type=int, default=None,
                        help="诊断用：覆盖历史构建期天数（正式实验使用冻结值 30）")
    parser.add_argument("--algorithms", default=None,
                        help="逗号分隔的算法子集（lr,rf,hgb）；默认全部")
    parser.add_argument("--decay-half-life", type=float, default=None,
                        help="时间衰减训练权重的半衰期（天），如 90；默认不衰减")
    parser.add_argument("--out-suffix", default="",
                        help="结果文件名后缀（如 _decay），避免覆盖对照结果")
    args = parser.parse_args()

    grids = dict(PARAM_GRIDS)
    if args.algorithms:
        wanted = [a.strip() for a in args.algorithms.split(",") if a.strip()]
        unknown = [a for a in wanted if a not in PARAM_GRIDS]
        if unknown:
            raise SystemExit(f"未知算法: {unknown}（可选: {list(PARAM_GRIDS)}）")
        grids = {a: PARAM_GRIDS[a] for a in wanted}

    def out(name: str) -> str:
        return str(config.REPORT_DIR / f"{name}{args.out_suffix}")

    sample, events = load_inputs(args.sample_rows)
    print(f"[load] 分析样本 {len(sample):,} 行，事件表 {len(events):,} 行"
          + (f"，算法 {list(grids)}"
             + (f"，时间衰减半衰期 {args.decay_half_life} 天"
                if args.decay_half_life else "")))

    print("[features] 构建 Set A / Set B ...")
    Xa, Xb, feat_meta = build_features(sample, events)
    print(f"  Set A: {Xa.shape[1]} 列；Set B 增量 {Xb.shape[1] - Xa.shape[1]} 列；"
          f"无历史行占比 {feat_meta['no_history_share']:.2%}")

    eligible, splits = make_temporal_splits(sample, buildup_days=args.buildup_days)
    pos = eligible["_sample_pos"].to_numpy()
    X_sets = {"A": Xa.iloc[pos].reset_index(drop=True),
              "B": Xb.iloc[pos].reset_index(drop=True)}
    y = eligible["clicked_7d"].reset_index(drop=True)
    train_sent = eligible["sent_at"].reset_index(drop=True)
    describe_splits(eligible, splits)

    print("[tune] 等预算网格搜索 ...")
    tuning, chosen = run_tuning(X_sets, y, splits, grids, train_sent,
                                args.decay_half_life)
    tuning.to_csv(out("tuning_results") + ".csv", index=False)

    # ------------------------------------------------------------------
    # 选定超参的 fold 级记录
    # ------------------------------------------------------------------
    records = tuning[tuning["param"] == tuning["algorithm"].map(chosen)].copy()
    records["evaluated_on"] = "dev_folds"

    # ------------------------------------------------------------------
    # holdout 终评（模型在全部开发集上重拟合）
    # ------------------------------------------------------------------
    hold_split = splits["holdout"]
    hold_y = y.iloc[hold_split.valid].to_numpy()
    hold_rows = eligible.iloc[hold_split.valid][
        ["message_id", "campaign_type", "campaign_id"]].reset_index(drop=True)
    hold_rows.insert(0, "clicked_7d", hold_y)

    base = ConstantBaseline().fit(None, y.iloc[hold_split.train])
    hold_metrics = [dict(
        model="constant", algorithm="baseline", feature_set="-",
        param=np.nan,
        **classification_metrics(hold_y, np.full(len(hold_y), base.prevalence_)))]

    print("[holdout] 拟合最终模型并评估 ...")
    hold_w = (time_decay_weights(train_sent.iloc[hold_split.train],
                                 args.decay_half_life)
              if args.decay_half_life else None)
    for algorithm in grids:
        for set_name, X in X_sets.items():
            t0 = time.time()
            score = fit_score(algorithm, chosen[algorithm],
                              X.iloc[hold_split.train], y.iloc[hold_split.train],
                              X.iloc[hold_split.valid], sample_weight=hold_w)
            m = classification_metrics(hold_y, score)
            hold_metrics.append(dict(
                model=f"{algorithm.upper()}-{set_name}", algorithm=algorithm,
                feature_set=set_name, param=chosen[algorithm], **m))
            hold_rows[f"{algorithm}_{set_name}"] = score
            print(f"  [holdout] {algorithm.upper()}-Set{set_name} "
                  f"AP={m['ap']:.4f} AUC={m['roc_auc']:.4f} "
                  f"Brier={m['brier']:.5f} ({time.time() - t0:.0f}s)")
    holdout_metrics = pd.DataFrame(hold_metrics)
    holdout_metrics.to_csv(out("results_holdout_metrics") + ".csv", index=False)

    holdout_model_rows = holdout_metrics[holdout_metrics["model"] != "constant"].copy()
    holdout_model_rows["fold"] = "holdout"
    holdout_model_rows["evaluated_on"] = "holdout"
    records_out = pd.concat([records, holdout_model_rows], ignore_index=True,
                            sort=False)
    records_out.to_csv(out("results_fold_metrics") + ".csv", index=False)

    # ------------------------------------------------------------------
    # RQ2: Set B − Set A 成对差（开发折）
    # ------------------------------------------------------------------
    rq2 = pd.concat(
        [paired_differences(records, metric).assign(metric=metric)
         for metric in ("ap", "brier")], ignore_index=True)
    rq2.to_csv(out("results_rq2_paired") + ".csv", index=False)

    # ------------------------------------------------------------------
    # RQ3: holdout 容量选择
    # ------------------------------------------------------------------
    model_cols = [c for c in hold_rows.columns
                  if c.split("_", 1)[0] in ("lr", "rf", "hgb")]
    rq3_parts = []
    for col in model_cols:
        algorithm, set_name = col.split("_", 1)
        per = selection_metrics_per_campaign(hold_rows, score_col=col)
        per["model"] = f"{algorithm.upper()}-{set_name}"
        rq3_parts.append(per)
    rq3_all = pd.concat(rq3_parts, ignore_index=True)
    rq3_all.to_csv(out("results_rq3_per_campaign") + ".csv", index=False)

    summary_rows = [aggregate_selection(per).assign(model=per["model"].iloc[0])
                    for per in rq3_parts]
    first = rq3_parts[0]
    random_rows = []
    for cap, g in first.groupby("capacity"):   # 随机对照的期望精度 = campaign 点击率
        expected_hits = (g["random_precision"] * g["k"]).sum()
        total_clicks = g["n_clicks_campaign"].sum()
        nonempty = g["n_clicks_campaign"] > 0
        random_rows.append({
            "model": "random", "capacity": cap, "n_campaigns": len(g),
            "precision_campaign_mean": g["random_precision"].mean(),
            "precision_recipient_weighted": expected_hits / g["k"].sum(),
            "lift_campaign_mean": 1.0 if nonempty.any() else np.nan,
            "n_campaigns_lift_undefined": int((~nonempty).sum()),
            "coverage_campaign_mean": (g.loc[nonempty, "k"] / g.loc[nonempty, "n_campaign"]).mean(),
            "n_selected": int(g["k"].sum()),
            "n_selected_clicks": expected_hits,
            "coverage_pooled": expected_hits / total_clicks if total_clicks else np.nan,
        })
    rq3_summary = pd.concat(summary_rows + [pd.DataFrame(random_rows)],
                            ignore_index=True)
    rq3_summary.to_csv(out("results_rq3_summary") + ".csv", index=False)

    # ------------------------------------------------------------------
    # markdown 报告
    # ------------------------------------------------------------------
    run_note = (f"算法 {list(grids)}"
                + (f"；时间衰减半衰期 {args.decay_half_life} 天"
                   if args.decay_half_life else "")
                + (f"；抽样 {args.sample_rows} 行" if args.sample_rows else ""))
    report = [
        "# DSC 5001 实验报告",
        f"生成时间: {pd.Timestamp.now():%Y-%m-%d %H:%M}；{run_note}\n",
        "## RQ1 预测质量（holdout）\n",
        holdout_metrics[["model", "n", "prevalence", "ap", "roc_auc", "brier"]]
        .to_markdown(index=False, floatfmt=".4f"),
        "\n## RQ1 开发折指标（选定超参）\n",
        records[["algorithm", "param", "fold", "feature_set",
                 "ap", "roc_auc", "brier"]]
        .to_markdown(index=False, floatfmt=".4f"),
        "\n## RQ2 Set B − Set A 成对差（开发折）\n",
        rq2.to_markdown(index=False, floatfmt=".4f"),
        "\n## RQ3 容量选择（holdout）\n",
        rq3_summary.to_markdown(index=False, floatfmt=".4f"),
        "\n## 特征元信息\n",
        f"- Set A 列: {feat_meta['set_a_columns']}",
        f"- Set B 增量列: {feat_meta['set_b_extra_columns']}",
        f"- 无历史行占比: {feat_meta['no_history_share']:.2%}",
    ]
    with open(out("experiment_report") + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    print(f"\n全部结果已写入 {config.REPORT_DIR}/ (后缀 '{args.out_suffix}')")


if __name__ == "__main__":
    main()

"""V2 主驱动：规则 / 池化 / GRU 三方法对照 + 容量选择差距分析。

流程（对应 design_v2）：
  1. 载入 V1 分析样本与事件表，构建 32 事件序列（leakage 自检）；
  2. 复用 V1 的时序划分（同一 holdout，保证与 V1 可比）；
  3. 三方法：
     - Rule  平滑历史点击率（廉价规则对照）
     - Pool  事件嵌入平均池化（同信息、不按顺序读的对照）
     - GRU   顺序读事件的序列模型
  4. holdout 评估 AP/AUC/Brier + 每场 campaign 容量选人；
  5. 关键输出：GRU − Rule 的每场差距是否稳定（campaign 分块 bootstrap 95% CI、
     分时期稳定性），回答"顺序读记录有没有额外价值"。

输出: reports/results_v2_metrics.csv / results_v2_per_campaign.csv /
      results_v2_gap_bootstrap.csv / v2_report.md / figures/v2_gap.png
用法: python -m src.train_v2 [--epochs 20]
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src import config
from src.evaluate import (aggregate_selection, classification_metrics,
                          paired_selection_gaps, selection_metrics_per_campaign)
from src.features import build_features, campaign_cutoffs, campaign_first_send
from src.models_v2 import (SeqNet, build_v2_matrices, predict_torch, score_checkpoint,
                           rule_scores, standardize_apply, standardize_fit,
                           topic_apply, topic_fit, train_torch)
from src.sequences import SEQ_LEN, build_sequences
from src.split import make_temporal_splits

def load_all() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    sample = pd.read_parquet(config.ANALYSIS_SAMPLE_PATH)
    events = pd.read_parquet(config.EMAIL_EVENTS_PATH)
    arrays = build_sequences(sample, events, SEQ_LEN)
    return sample, events, arrays


def early_stop_indices(sample: pd.DataFrame, cutoffs: pd.Series,
                       development: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    keys = ["campaign_type", "campaign_id"]
    dev = sample.iloc[development][keys + ["sent_at"]].assign(
        cutoff=cutoffs.iloc[development].to_numpy())
    starts = dev.groupby(keys, observed=True)["cutoff"].first().sort_values()
    if len(starts) < 2:
        raise ValueError("早停至少需要两个开发集 campaign")
    boundary = starts.iloc[int(0.9 * len(starts))]
    validation = dev["cutoff"] >= boundary
    mature = dev["sent_at"] + pd.Timedelta(days=config.CLICK_WINDOW_DAYS) <= boundary
    if not (mature & ~validation).any() or not validation.any():
        raise ValueError("早停集为空，请检查 campaign 时间覆盖")
    return development[(mature & ~validation).to_numpy()], development[validation.to_numpy()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=64)
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(config.RANDOM_SEED)
    print(f"[v2] 设备: {device}")

    sample, events, arrays = load_all()
    Xa, Xb, _ = build_features(sample, events)
    mats = build_v2_matrices(sample, Xa, Xb)
    eligible, splits = make_temporal_splits(sample)
    pos = eligible["_sample_pos"].to_numpy()           # eligible -> 样本行号
    hold = splits["holdout"]
    tr_rows, va_rows = pos[hold.train], pos[hold.valid]  # 样本行号
    fit_rows, stop_rows = early_stop_indices(sample, campaign_cutoffs(sample, events), tr_rows)
    print(f"[v2] 开发拟合 {len(fit_rows):,}；早停验证 {len(stop_rows):,}")

    y_all = mats["y"]
    prev_train = float(y_all[tr_rows].mean())

    # ---- 1) 规则基线 ----
    rule_va = rule_scores(Xb.iloc[va_rows].reset_index(drop=True), prev_train)
    print(f"[v2] Rule 就绪（训练集流行率 {prev_train:.4%}）")

    # ---- 2) 池化与 GRU ----
    fill_l, mean_l, std_l = standardize_fit(mats["long"][fit_rows])
    fill_a, mean_a, std_a = standardize_fit(mats["num_a"][fit_rows])
    vocab = topic_fit(mats["topic"][fit_rows])

    tensors = {
        "seq_type": torch.as_tensor(arrays["seq_type"], dtype=torch.long,
                                    device=device),
        "seq_dt": torch.as_tensor(arrays["seq_dt"], dtype=torch.float32,
                                  device=device),
        "seq_mask": torch.as_tensor(arrays["seq_mask"], dtype=torch.bool,
                                    device=device),
        "long_x": torch.as_tensor(standardize_apply(
            mats["long"], fill_l, mean_l, std_l), dtype=torch.float32,
            device=device),
        "num_x": torch.as_tensor(standardize_apply(
            mats["num_a"], fill_a, mean_a, std_a), dtype=torch.float32,
            device=device),
        "topic_x": torch.as_tensor(topic_apply(mats["topic"], vocab),
                                   dtype=torch.long, device=device),
        "y": torch.as_tensor(y_all, dtype=torch.float32, device=device),
    }
    va_idx = np.asarray(va_rows)

    predictions: dict[str, np.ndarray] = {"Rule": rule_va}
    for name, mode in (("Pool", "pool"), ("GRU", "gru")):
        print(f"[v2] 训练 {name} ...")
        model = SeqNet(n_topics=len(vocab), mode=mode, hidden=args.hidden)
        model, curve = train_torch(model, tensors, stop_rows, fit_rows,
                                   device=device, epochs=args.epochs,
                                   log_prefix=name)
        predictions[name] = predict_torch(model, tensors, va_idx, device)
        print(f"[v2] {name} 完成（验证曲线 {len(curve)} 轮, best={max(curve):.4f}）")
        checkpoint = config.INTERIM_DIR / f"v2_{mode}.pt"
        torch.save({
            "state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
            "model_args": {"n_topics": len(vocab), "mode": mode, "hidden": args.hidden},
            "topic_vocab": vocab, "seq_len": SEQ_LEN,
            "long_scaler": [value.tolist() for value in (fill_l, mean_l, std_l)],
            "context_scaler": [value.tolist() for value in (fill_a, mean_a, std_a)],
        }, checkpoint)
        probe = va_idx[:64]
        reloaded = score_checkpoint(
            checkpoint, {key: value[probe] for key, value in mats.items()},
            {key: value[probe] for key, value in arrays.items()})
        np.testing.assert_allclose(reloaded, predictions[name][:len(probe)],
                                   atol=2e-5, rtol=2e-4)

    y_va = y_all[va_idx]
    rows = []
    for name, score in predictions.items():
        rows.append({"model": name,
                     **classification_metrics(y_va, score)})
    metrics = pd.DataFrame(rows).sort_values("ap", ascending=False)
    metrics.to_csv(config.REPORT_DIR / "results_v2_metrics.csv", index=False)
    print("\n[v2] holdout 指标:\n", metrics.to_string(index=False))

    # ---- 3) 容量选人 + GRU−Rule 差距 ----
    hold_df = eligible.iloc[hold.valid][
        ["message_id", "campaign_type", "campaign_id", "sent_at",
         "clicked_7d"]].reset_index(drop=True)
    per = []
    for name, score in predictions.items():
        d = hold_df.copy()
        d["score"] = score
        p = selection_metrics_per_campaign(d, score_col="score")
        p["model"] = name
        per.append(p)
    per_all = pd.concat(per, ignore_index=True)
    per_all.to_csv(config.REPORT_DIR / "results_v2_per_campaign.csv",
                   index=False)

    key = ["campaign_type", "campaign_id"]
    starts = campaign_first_send(events)
    contrasts = [("GRU", "Rule"), ("GRU", "Pool")]
    boot = paired_selection_gaps(per_all, starts, contrasts)
    boot.to_csv(config.REPORT_DIR / "results_v2_gap_bootstrap.csv", index=False)
    wide = per_all.pivot(index=key + ["capacity"], columns="model",
                         values="precision_at_k").reset_index()
    campaign_order = starts.reindex(pd.MultiIndex.from_frame(wide[key].drop_duplicates()))
    campaign_order = campaign_order.sort_values(kind="stable")
    periods = pd.Series(index=campaign_order.index, dtype="object")
    for label, positions in zip(("早", "中", "晚"), np.array_split(np.arange(len(periods)), 3)):
        periods.iloc[positions] = label
    wide = wide.join(periods.rename("period"), on=key)
    periods_table = (
        wide.assign(gru_minus_rule=wide["GRU"] - wide["Rule"],
                    gru_minus_pool=wide["GRU"] - wide["Pool"])
        .groupby(["capacity", "period"])[["gru_minus_rule", "gru_minus_pool"]]
        .agg(["mean", "count"]).reset_index()
    )

    # ---- 4) 图 ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for contrast, group in boot.groupby("contrast"):
        line, = ax.plot(group["capacity"], group["mean_gap"], "o-", label=contrast)
        ax.vlines(group["capacity"], group["ci_low"], group["ci_high"], color=line.get_color())
    ax.axhline(0, color="#C44E52", ls="--", lw=1)
    ax.set_xlabel("Capacity")
    ax.set_ylabel("Mean paired per-campaign precision gap")
    ax.set_title("Capacity selection: GRU vs Rule and Pool")
    ax.legend()
    fig.tight_layout()
    (config.REPORT_DIR / "figures").mkdir(exist_ok=True)
    fig.savefig(config.REPORT_DIR / "figures" / "v2_gap.png", dpi=150)
    plt.close(fig)

    # ---- 5) 报告 ----
    lines = [
        "# V2 序列模型实验报告（规则 / 池化 / GRU）",
        f"生成时间: {pd.Timestamp.now():%Y-%m-%d %H:%M}；序列长度 {SEQ_LEN}；"
        f"设备 {device}\n",
        "## holdout 整体指标\n",
        metrics.to_markdown(index=False, floatfmt=".4f"),
        "\n## 容量选人（holdout 各方法汇总）\n",
        pd.concat([aggregate_selection(per_all[per_all["model"] == m])
                   .assign(model=m)
                   for m in predictions]).to_markdown(index=False,
                                                       floatfmt=".4f"),
        "\n## 配对精度差（按活动首发所在周分块，近似 95% CI）\n",
        boot.to_markdown(index=False, floatfmt=".4f"),
        "\n## 按活动首发时间分三段（描述性结果）\n",
        periods_table.to_markdown(index=False, floatfmt=".4f"),
        "\n结论要点：",
        f"- GRU vs Rule 的 AP 差 = "
        f"{metrics.loc[metrics.model=='GRU','ap'].iloc[0] - metrics.loc[metrics.model=='Rule','ap'].iloc[0]:+.4f}；"
        f"GRU vs Pool 的 AP 差 = "
        f"{metrics.loc[metrics.model=='GRU','ap'].iloc[0] - metrics.loc[metrics.model=='Pool','ap'].iloc[0]:+.4f}"
        "。两者输入相同但架构不同，差值不能单独归因于顺序。",
        "- Pool / GRU 使用正类加权训练，未校准输出仅作排序分数；Brier 用于检验其概率误差。",
        "图: figures/v2_gap.png",
    ]
    (config.REPORT_DIR / "v2_report.md").write_text("\n".join(lines),
                                                    encoding="utf-8")
    print(f"\n[v2] 全部结果已写入 {config.REPORT_DIR}/ (v2_* 与 figures/v2_gap.png)")


if __name__ == "__main__":
    main()

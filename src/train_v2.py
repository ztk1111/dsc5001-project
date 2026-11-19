"""V2 主驱动：规则 / 池化 / GRU 三方法对照 + 容量选择差距分析。

流程（对应 design_v2）：
  1. 载入 V1 分析样本与事件表，构建 32 事件序列（leakage 自检）；
  2. 复用 V1 的时序划分（同一 holdout，保证与 V1 可比）；
  3. 三方法：
     - Rule  平滑历史点击率（廉价规则对照）
     - Pool  事件嵌入平均池化（同信息、不按顺序读的对照）
     - GRU   顺序读事件的序列模型
     另附 V1 最优模型（RF-SetB）在同一 holdout 的结果作参照；
  4. holdout 评估 AP/AUC/Brier + 每场 campaign 容量选人；
  5. 关键输出：GRU − Rule 的每场差距是否稳定（campaign 分块 bootstrap 95% CI、
     分时期稳定性），回答"顺序读记录有没有额外价值"。

输出: reports/results_v2_metrics.csv / results_v2_per_campaign.csv /
      results_v2_gap_bootstrap.csv / v2_report.md / figures/v2_gap.png
用法: python -m src.train_v2 [--epochs 20] [--skip-train](只跑规则)
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config
from src.evaluate import (aggregate_selection, classification_metrics,
                          selection_metrics_per_campaign)
from src.features import build_features
from src.models_v2 import (SeqNet, build_v2_matrices, predict_torch,
                           rule_scores, standardize_apply, standardize_fit,
                           topic_apply, topic_fit, train_torch)
from src.sequences import SEQ_LEN, SEQ_PATH, build_sequences
from src.split import make_temporal_splits

CAPS = (0.10, 0.20, 0.30)
B = 1000  # bootstrap 次数


def load_all() -> tuple[pd.DataFrame, dict[str, np.ndarray], pd.DataFrame]:
    sample = pd.read_parquet(config.ANALYSIS_SAMPLE_PATH)
    events = pd.read_parquet(config.EMAIL_EVENTS_PATH)
    if SEQ_PATH.exists():
        arrays = dict(np.load(SEQ_PATH))
    else:
        print("[v2] sequences.npz 不存在，现场构建 ...")
        arrays = build_sequences(sample, events, SEQ_LEN)
        np.savez_compressed(SEQ_PATH, **arrays)
    return sample, events, arrays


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

    y_all = mats["y"]
    prev_train = float(y_all[tr_rows].mean())

    # ---- 1) 规则基线 ----
    rule_va = rule_scores(Xb.iloc[va_rows].reset_index(drop=True), prev_train)
    print(f"[v2] Rule 就绪（训练集流行率 {prev_train:.4%}）")

    # ---- 2) 池化与 GRU ----
    fill_l, mean_l, std_l = standardize_fit(mats["long"][tr_rows])
    fill_a, mean_a, std_a = standardize_fit(mats["num_a"][tr_rows])
    vocab = topic_fit(mats["topic"][tr_rows])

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
        "sent_rank": torch.as_tensor(
            sample["sent_at"].rank(method="first").to_numpy(),
            dtype=torch.float32),
    }
    tr_idx = torch.as_tensor(tr_rows)
    va_idx = np.asarray(va_rows)

    predictions: dict[str, np.ndarray] = {"Rule": rule_va}
    for name, mode in (("Pool", "pool"), ("GRU", "gru")):
        print(f"[v2] 训练 {name} ...")
        model = SeqNet(n_topics=len(vocab), mode=mode, hidden=args.hidden)
        model, curve = train_torch(model, tensors, va_idx, tr_idx.numpy(),
                                   device=device, epochs=args.epochs,
                                   log_prefix=name)
        predictions[name] = predict_torch(model, tensors, va_idx, device)
        print(f"[v2] {name} 完成（验证曲线 {len(curve)} 轮, best={max(curve):.4f}）")
        torch.save(model.state_dict(),
                   config.INTERIM_DIR / f"v2_{mode}.pt")

    y_va = y_all[va_idx]
    rows = []
    for name, score in predictions.items():
        rows.append({"model": name,
                     **classification_metrics(y_va, score)})
    v1 = pd.read_csv(config.REPORT_DIR / "results_holdout_metrics.csv")
    for _, r in v1[v1["model"].isin(["constant", "RF-B"])].iterrows():
        rows.append({"model": f"V1:{r['model']}", "ap": r["ap"],
                     "roc_auc": r["roc_auc"], "brier": r["brier"],
                     "n": r["n"], "prevalence": r["prevalence"]})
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

    rng = np.random.default_rng(config.RANDOM_SEED)
    boot_rows, period_rows = [], []
    wide = per_all.pivot_table(index=["campaign_type", "campaign_id", "capacity"],
                               columns="model", values="precision_at_k")
    wide = wide.reset_index()
    for cap in CAPS:
        g = wide[wide["capacity"] == cap]
        gap = (g["GRU"] - g["Rule"]).to_numpy()
        boot = np.array([rng.choice(gap, size=len(gap), replace=True).mean()
                         for _ in range(B)])
        boot_rows.append({
            "capacity": cap, "mean_gap": gap.mean(),
            "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
            "share_positive": float((gap > 0).mean()), "n_campaigns": len(gap)})
    # 分时期稳定性：holdout 按发送时间三等分
    hold_df["period"] = pd.qcut(hold_df["sent_at"], 3,
                                labels=["早", "中", "晚"])
    key = ["campaign_type", "campaign_id"]
    camp_period = hold_df.groupby(key, observed=True)["period"].agg(
        lambda s: s.mode().iloc[0])
    wide_p = wide.merge(camp_period.reset_index(), on=key, how="left")
    for cap in CAPS:
        for period, g in wide_p[wide_p["capacity"] == cap].groupby("period"):
            boot_rows.append({
                "capacity": f"{cap:g}|{period}",
                "mean_gap": (g["GRU"] - g["Rule"]).mean(),
                "ci_low": np.nan, "ci_high": np.nan,
                "share_positive": float(((g["GRU"] - g["Rule"]) > 0).mean()),
                "n_campaigns": len(g)})
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(config.REPORT_DIR / "results_v2_gap_bootstrap.csv", index=False)

    # ---- 4) 图 ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    plot_df = boot[boot["capacity"].isin(CAPS)]
    ax.errorbar(plot_df["capacity"], plot_df["mean_gap"],
                yerr=[plot_df["mean_gap"] - plot_df["ci_low"],
                      plot_df["ci_high"] - plot_df["mean_gap"]],
                fmt="o-", capsize=4, color="#4C72B0", label="GRU − Rule")
    ax.axhline(0, color="#C44E52", ls="--", lw=1)
    ax.set_xlabel("Capacity")
    ax.set_ylabel("Per-campaign precision gap (GRU − Rule)")
    ax.set_title("Does sequential reading beat the smoothed-rate rule?")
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
        "\n## GRU − Rule 的每场差距（campaign 分块 bootstrap, 95% CI）\n",
        boot.to_markdown(index=False, floatfmt=".4f"),
        "\n结论要点：",
        f"- GRU vs Rule 的 AP 差 = "
        f"{metrics.loc[metrics.model=='GRU','ap'].iloc[0] - metrics.loc[metrics.model=='Rule','ap'].iloc[0]:+.4f}；"
        f"GRU vs Pool 的 AP 差 = "
        f"{metrics.loc[metrics.model=='GRU','ap'].iloc[0] - metrics.loc[metrics.model=='Pool','ap'].iloc[0]:+.4f}"
        "（Pool 与 GRU 同信息、只差顺序读取）。",
        "- 若 GRU≈Pool≈Rule：简单规则已利用大部分历史价值（同样是有用结论）。",
        "图: figures/v2_gap.png",
    ]
    (config.REPORT_DIR / "v2_report.md").write_text("\n".join(lines),
                                                    encoding="utf-8")
    print(f"\n[v2] 全部结果已写入 {config.REPORT_DIR}/ (v2_* 与 figures/v2_gap.png)")


if __name__ == "__main__":
    main()

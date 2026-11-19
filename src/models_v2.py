"""V2 序列模型：平滑历史点击率规则、池化模型、GRU 模型（PyTorch）。

三个方法对应 design_v2 的主实验与两个对照：

  1. 规则（Rule）: 平滑历史点击率
     score = (hist_click_count + α·p_train) / (hist_emails_total + α)，α=5。
     作用：检验复杂模型相对廉价规则的增量收益。
  2. 池化（Pooling）: 对最近 32 个事件做嵌入后**取平均**，
     与长期特征、活动信息拼接 → MLP。与 GRU 看同样的事件与时间信息，
     唯一区别是不按顺序读——用于检验"按顺序读记录"本身的额外价值。
  3. GRU: 同上但用 GRU 逐事件更新状态，取最后隐状态作为动态客户表示。

输入三路（全部发送前可知）：
  - 事件序列 (seq_type, seq_dt, seq_mask)，来自 sequences.py；
  - 长期特征 = V1 Set B 的 8 项历史总量特征；
  - 活动信息 = 数值型 Set A（标题长度、发送日历、节假日距离）+ topic 嵌入。

类不平衡用 pos_weight 处理；训练按时间排序取尾部 10% 作验证集早停，
不触碰 holdout。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src import config

RULE_ALPHA = 5.0
LONG_COLS = ["hist_emails_30d", "hist_emails_total", "days_since_last_email",
             "hist_open_count", "hist_click_count", "hist_open_rate",
             "hist_click_rate", "no_history_flag"]
NUMA_COLS = ["camp_subject_length", "send_dow", "send_hour", "send_month",
             "send_is_weekend", "days_to_holiday", "days_from_holiday"]
N_EVENT_TYPES = 4  # 0=pad, 1=sent, 2=opened, 3=clicked


# ---------------------------------------------------------------------------
# 数据矩阵
# ---------------------------------------------------------------------------
def build_v2_matrices(sample: pd.DataFrame, set_a: pd.DataFrame,
                      long_hist: pd.DataFrame) -> dict[str, np.ndarray]:
    """把样本整理成 V2 模型用的数值矩阵（样本行序）。

    set_a / long_hist 分别是 V1 的 Set A（取数值列）与 Set B（取历史总量列）。
    """
    long = long_hist[LONG_COLS].to_numpy(dtype=np.float32)
    num_a = set_a[NUMA_COLS].to_numpy(dtype=np.float32)
    topic = sample["camp_topic"].fillna("__na__").astype(str).to_numpy()
    return {"long": long, "num_a": num_a, "topic": topic,
            "y": sample["clicked_7d"].to_numpy(dtype=np.float32)}


def standardize_fit(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按列标准化（NaN→列中位数），返回 fill_value/mean/std 供验证集复用。"""
    fill = np.nanmedian(mat, axis=0)
    mat = np.where(np.isnan(mat), fill, mat)
    mean = mat.mean(axis=0)
    std = mat.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return fill, mean, std


def standardize_apply(mat: np.ndarray, fill, mean, std) -> np.ndarray:
    return (np.where(np.isnan(mat), fill, mat) - mean) / std


def topic_fit(topic: np.ndarray) -> dict[str, int]:
    levels = sorted(pd.unique(topic))
    return {t: i for i, t in enumerate(levels)}


def topic_apply(topic: np.ndarray, vocab: dict[str, int]) -> np.ndarray:
    unk = len(vocab)
    return np.array([vocab.get(t, unk) for t in topic], dtype=np.int64)


# ---------------------------------------------------------------------------
# 1) 规则基线（无 torch）
# ---------------------------------------------------------------------------
def rule_scores(sample_hist: pd.DataFrame, train_prevalence: float,
                alpha: float = RULE_ALPHA) -> np.ndarray:
    """平滑历史点击率。sample_hist 需含 hist_click_count / hist_emails_total。"""
    clicks = sample_hist["hist_click_count"].fillna(0).to_numpy(dtype=np.float64)
    total = sample_hist["hist_emails_total"].fillna(0).to_numpy(dtype=np.float64)
    return (clicks + alpha * train_prevalence) / (total + alpha)


# ---------------------------------------------------------------------------
# 2/3) 池化与 GRU（torch）
# ---------------------------------------------------------------------------
class SeqNet(nn.Module):
    """事件编码 + 融合 MLP。mode='pool' 为平均池化，mode='gru' 为顺序 GRU。"""

    def __init__(self, n_topics: int, mode: str = "gru", hidden: int = 64,
                 emb_dim: int = 16):
        super().__init__()
        self.mode = mode
        self.type_emb = nn.Embedding(N_EVENT_TYPES, emb_dim, padding_idx=0)
        self.dt_mlp = nn.Sequential(nn.Linear(1, emb_dim), nn.ReLU())
        if mode == "gru":
            self.encoder = nn.GRU(emb_dim * 2, hidden, batch_first=True)
        self.topic_emb = nn.Embedding(n_topics + 1, 8)  # +1 给未见 topic
        n_state = hidden if mode == "gru" else emb_dim * 2
        self.head = nn.Sequential(
            nn.Linear(n_state + len(LONG_COLS) + len(NUMA_COLS) + 8, 128),
            nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 32), nn.ReLU(),
            nn.Linear(32, 1))

    def forward(self, seq_type, seq_dt, seq_mask, long_x, num_x, topic_x):
        emb = torch.cat([self.type_emb(seq_type),
                         self.dt_mlp(seq_dt.unsqueeze(-1))], dim=-1)
        if self.mode == "gru":
            lengths = seq_mask.sum(dim=1).clamp(min=1)
            packed = nn.utils.rnn.pack_padded_sequence(
                emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, h_n = self.encoder(packed)
            state = h_n[-1].masked_fill(~seq_mask.any(dim=1, keepdim=True), 0)
        else:  # 平均池化：对有效事件取均值（无有效事件时全零）
            mask = seq_mask.unsqueeze(-1).to(emb.dtype)
            summed = (emb * mask).sum(dim=1)
            state = summed / mask.sum(dim=1).clamp(min=1.0)
        x = torch.cat([state, long_x, num_x, self.topic_emb(topic_x)], dim=-1)
        return self.head(x).squeeze(-1)


def train_torch(model: SeqNet, tensors: dict[str, torch.Tensor],
                es_i: np.ndarray, tr_i: np.ndarray,
                *, device: str, epochs: int = 20, batch: int = 4096,
                lr: float = 1e-3, patience: int = 3,
                log_prefix: str = "") -> tuple[SeqNet, list[float]]:
    """在调用方提供的开发集时间验证切分上早停。"""
    from sklearn.metrics import average_precision_score

    model = model.to(device)
    positives = tensors["y"][tr_i].sum().item()
    pos_w = torch.tensor([(tr_i.size - positives) / max(positives, 1.0)],
                         device=device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best_ap, best_state, bad, ap_curve = -1.0, None, 0, []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(tr_i), device=device)
        for b in range(0, len(tr_i), batch):
            idx = tr_i[perm[b:b + batch].cpu().numpy()]
            logits = model(*(tensors[k][idx] for k in
                             ("seq_type", "seq_dt", "seq_mask",
                              "long_x", "num_x", "topic_x")))
            loss = lossf(logits, tensors["y"][idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        ap = average_precision_score(
            tensors["y"][es_i].cpu().numpy(),
            predict_torch(model, tensors, es_i, device, batch=batch))
        ap_curve.append(float(ap))
        if ap > best_ap:
            best_ap, best_state, bad = ap, \
                {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
        if log_prefix:
            print(f"  [{log_prefix}] epoch {epoch + 1}: 验证 AP={ap:.4f}"
                  f"（best {best_ap:.4f}）")
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, ap_curve


@torch.no_grad()
def predict_torch(model: SeqNet, tensors: dict[str, torch.Tensor],
                  idx: np.ndarray, device: str, batch: int = 8192) -> np.ndarray:
    model.eval().to(device)
    out = []
    for b in range(0, len(idx), batch):
        sl = idx[b:b + batch]
        logits = model(*(tensors[k][sl] for k in
                         ("seq_type", "seq_dt", "seq_mask",
                          "long_x", "num_x", "topic_x")))
        out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out)


def score_checkpoint(path, matrices: dict[str, np.ndarray],
                     sequences: dict[str, np.ndarray]) -> np.ndarray:
    """用已保存的预处理参数在 CPU 对相同行序的矩阵和事件序列打分。"""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = SeqNet(**saved["model_args"])
    model.load_state_dict(saved["state_dict"])
    count = len(matrices["topic"])
    expected = (count, saved["seq_len"])
    if any(sequences[key].shape != expected for key in ("seq_type", "seq_dt", "seq_mask")):
        raise ValueError("序列形状与 checkpoint 或样本行数不匹配")
    if count == 0:
        return np.empty(0, dtype=np.float32)
    tensors = {
        "seq_type": torch.as_tensor(sequences["seq_type"], dtype=torch.long),
        "seq_dt": torch.as_tensor(sequences["seq_dt"], dtype=torch.float32),
        "seq_mask": torch.as_tensor(sequences["seq_mask"], dtype=torch.bool),
        "long_x": torch.as_tensor(standardize_apply(
            matrices["long"], *saved["long_scaler"]), dtype=torch.float32),
        "num_x": torch.as_tensor(standardize_apply(
            matrices["num_a"], *saved["context_scaler"]), dtype=torch.float32),
        "topic_x": torch.as_tensor(topic_apply(matrices["topic"], saved["topic_vocab"]),
                                   dtype=torch.long),
    }
    return predict_torch(model, tensors, np.arange(count), "cpu")

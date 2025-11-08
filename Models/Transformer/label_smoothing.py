# label_smoothing.py
import torch
import torch.nn.functional as F


def label_smoothing_cross_entropy(
    logits,
    targets,
    smoothing: float = 0.1,
    ignore_index: int | None = None,
):
    """
    Label smoothing cross entropy.

    logits:   (B,C) 或 (B,T,C)
    targets:  (B,) 或 (B,T) int64
    smoothing: e.g. 0.1

    返回: 标量 loss
    """
    if logits.dim() == 2:
        # (B,C)
        log_probs = F.log_softmax(logits, dim=-1)  # (B,C)
        n_classes = logits.size(-1)

        if ignore_index is not None:
            mask = (targets != ignore_index)
            log_probs = log_probs[mask]
            targets = targets[mask]

        # 负 log-likelihood（针对正确类）
        nll_loss = -log_probs[torch.arange(targets.size(0)), targets]  # (N,)
        # 对所有类均匀的 log-prob 均值（smooth term）
        smooth_loss = -log_probs.mean(dim=-1)                          # (N,)

        eps = smoothing
        loss = (1.0 - eps) * nll_loss + eps * smooth_loss
        return loss.mean()

    else:
        # 展平时间维，复用上面的逻辑
        num_classes = logits.size(-1)
        logits_flat = logits.reshape(-1, num_classes)
        targets_flat = targets.reshape(-1)
        return label_smoothing_cross_entropy(
            logits_flat, targets_flat, smoothing=smoothing, ignore_index=ignore_index
        )
        
import numpy as np


def label_smoothing_ce_np(scores, y_true, smoothing=0.1, eps=1e-12):
    """
    Numpy 版 label smoothing cross entropy（多分类）。

    scores: (N,C) 未归一化分数 (logits)
    y_true: (N,) int, 正确类别索引
    smoothing: e.g. 0.1
    """
    N, C = scores.shape
    # softmax
    scores_shift = scores - scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(scores_shift)
    probs = exp_scores / (exp_scores.sum(axis=1, keepdims=True) + eps)

    # 构造平滑后的“soft” label：
    # 正类: 1 - eps
    # 其他类: eps / (C-1)
    eps_s = smoothing
    soft_targets = np.full((N, C), eps_s / (C - 1), dtype=np.float32)
    soft_targets[np.arange(N), y_true] = 1.0 - eps_s

    # CE = - sum_i sum_c soft_targets[i,c] * log(probs[i,c])
    log_probs = np.log(probs + eps)
    loss = - (soft_targets * log_probs).sum(axis=1).mean()
    return loss
# ============================================================
# kl_divergence.py   (discrete distributions)
# ============================================================
import numpy as np

def kl_divergence(p, q, eps=1e-12, reduction="batchmean"):
    """
    KL(p || q) = sum p * log(p / q)
    p, q: (N, C) 概率分布或非负值（内部会做归一化）
    reduction: "batchmean" | "sum" | "none"
    """
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)

    # 归一化，确保是分布
    p = p / np.sum(p, axis=1, keepdims=True)
    q = q / np.sum(q, axis=1, keepdims=True)

    kl = np.sum(p * (np.log(p) - np.log(q)), axis=1)  # (N,)

    if reduction == "batchmean":
        return np.mean(kl)
    elif reduction == "sum":
        return np.sum(kl)
    elif reduction == "none":
        return kl
    else:
        raise ValueError("reduction must be 'batchmean', 'sum', or 'none'")
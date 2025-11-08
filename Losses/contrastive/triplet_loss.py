# ============================================================
# triplet_loss.py
# ============================================================
import numpy as np

def pairwise_distance_sq(a, b):
    """
    L2 距离的平方: ||a-b||^2
    a, b: (..., D)
    """
    diff = a - b
    return np.sum(diff ** 2, axis=-1)

def triplet_loss(anchor, positive, negative, margin=1.0, reduction="mean"):
    """
    Triplet loss:
    L = max(0, d(a,p) - d(a,n) + margin)
    anchor, positive, negative: (N, D)
    """
    d_ap = pairwise_distance_sq(anchor, positive)
    d_an = pairwise_distance_sq(anchor, negative)
    loss = np.maximum(0.0, d_ap - d_an + margin)

    if reduction == "mean":
        return np.mean(loss)
    elif reduction == "sum":
        return np.sum(loss)
    elif reduction == "none":
        return loss
    else:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")
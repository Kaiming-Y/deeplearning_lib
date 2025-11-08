# ============================================================
# contrastive_loss.py
# ============================================================
import numpy as np

def contrastive_loss(x1, x2, y, margin=1.0, reduction="mean"):
    """
    Contrastive loss for Siamese:
    y=1: similar, y=0: dissimilar
    L = y * d^2 + (1-y) * max(0, margin - d)^2
    x1, x2: (N, D)
    y: (N,) in {0,1}
    """
    diff = x1 - x2
    dist = np.sqrt(np.sum(diff ** 2, axis=1) + 1e-12)  # (N,)
    pos_term = y * (dist ** 2)
    neg_term = (1 - y) * np.maximum(0.0, margin - dist) ** 2
    loss = pos_term + neg_term

    if reduction == "mean":
        return np.mean(loss)
    elif reduction == "sum":
        return np.sum(loss)
    elif reduction == "none":
        return loss
    else:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")
# ============================================================
# focal_loss_binary.py
# ============================================================
import numpy as np
from binary_cross_entropy_with_logits import sigmoid

def focal_loss_binary_with_logits(logits, y_true, alpha=0.25, gamma=2.0,
                                  eps=1e-12, reduction="mean"):
    """
    Focal loss (binary) with logits.
    logits: (N,)
    y_true: (N,), 0/1
    """
    p = sigmoid(logits)
    y = y_true

    # p_t: 若 y=1 则 p, 若 y=0 则 1-p
    p_t = y * p + (1 - y) * (1 - p)
    # alpha_t
    alpha_t = y * alpha + (1 - y) * (1 - alpha)

    # focal loss: - alpha_t (1 - p_t)^gamma * log(p_t)
    loss = -alpha_t * (1 - p_t) ** gamma * np.log(p_t + eps)

    if reduction == "mean":
        return np.mean(loss)
    elif reduction == "sum":
        return np.sum(loss)
    elif reduction == "none":
        return loss
    else:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")
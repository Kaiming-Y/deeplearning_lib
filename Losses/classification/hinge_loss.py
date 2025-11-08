# ============================================================
# hinge_loss.py   (multiclass SVM / Crammer–Singer)
# ============================================================
import numpy as np

def hinge_loss(scores, y_true, delta=1.0, reg=0.0, W=None):
    """
    Multiclass hinge (SVM) loss.
    scores: (N, C)
    y_true: (N,)
    delta: margin
    W: 可选，用于加 L2 正则
    """
    N, C = scores.shape
    correct_scores = scores[np.arange(N), y_true][:, None]  # (N,1)
    margins = np.maximum(0.0, scores - correct_scores + delta)
    margins[np.arange(N), y_true] = 0.0
    loss = np.sum(margins) / N

    if W is not None and reg > 0.0:
        loss += reg * np.sum(W * W)
    return loss

def hinge_loss_grad(scores, y_true, delta=1.0):
    """
    对 scores 的梯度 dL/dscores.
    """
    N, C = scores.shape
    correct_scores = scores[np.arange(N), y_true][:, None]
    margins = scores - correct_scores + delta
    margins[np.arange(N), y_true] = 0.0

    mask = (margins > 0).astype(float)  # (N, C)
    # 每行中 >0 的数量
    row_sum = np.sum(mask, axis=1)
    mask[np.arange(N), y_true] = -row_sum

    grad = mask / N
    return grad
# ============================================================
# smooth_l1_loss.py  (Huber loss)
# ============================================================
import numpy as np

def smooth_l1_loss(y_pred, y_true, beta=1.0, reduction="mean"):
    """
    Smooth L1 / Huber loss:
    |x| < beta: 0.5 * x^2 / beta
    else: |x| - 0.5 * beta
    """
    diff = y_pred - y_true
    abs_diff = np.abs(diff)

    quadratic = np.minimum(abs_diff, beta)
    # 0.5 * x^2 / beta when |x| < beta
    loss = 0.5 * (quadratic ** 2) / beta + (abs_diff - quadratic)

    if reduction == "mean":
        return np.mean(loss)
    elif reduction == "sum":
        return np.sum(loss)
    elif reduction == "none":
        return loss
    else:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")

def smooth_l1_loss_grad(y_pred, y_true, beta=1.0, reduction="mean"):
    """
    dL/dy_pred for Smooth L1.
    """
    diff = y_pred - y_true
    abs_diff = np.abs(diff)
    grad = np.where(abs_diff < beta, diff / beta, np.sign(diff))

    N = y_pred.shape[0]
    if reduction == "mean":
        grad /= N
    elif reduction == "sum":
        pass
    elif reduction == "none":
        pass
    else:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")
    return grad
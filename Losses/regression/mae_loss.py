# ============================================================
# mae_loss.py
# ============================================================
import numpy as np

def mae_loss(y_pred, y_true, reduction="mean"):
    """
    Mean Absolute Error (MAE) loss.
    """
    diff = y_pred - y_true
    loss = np.abs(diff)
    if reduction == "mean":
        return np.mean(loss)
    elif reduction == "sum":
        return np.sum(loss)
    elif reduction == "none":
        return loss
    else:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")

def mae_loss_grad(y_pred, y_true, reduction="mean"):
    """
    dL/dy_pred for MAE.
    注意在 diff=0 的点处不可导，这里约定导数为 0。
    """
    diff = y_pred - y_true
    grad = np.sign(diff)  # sign(0) = 0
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
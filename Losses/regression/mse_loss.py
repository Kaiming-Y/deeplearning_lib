# ============================================================
# mse_loss.py
# ============================================================
import numpy as np

def mse_loss(y_pred, y_true, reduction="mean"):
    """
    Mean Squared Error (MSE) loss.

    y_pred: (N, ...) 预测值
    y_true: (N, ...) 真实值
    reduction: "mean" | "sum" | "none"
    """
    diff = y_pred - y_true
    loss = diff ** 2
    if reduction == "mean":
        return np.mean(loss)
    elif reduction == "sum":
        return np.sum(loss)
    elif reduction == "none":
        return loss
    else:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")

def mse_loss_grad(y_pred, y_true, reduction="mean"):
    """
    dL/dy_pred for MSE.
    """
    N = y_pred.shape[0]
    grad = 2.0 * (y_pred - y_true)
    if reduction == "mean":
        grad /= N
    elif reduction == "sum":
        pass
    elif reduction == "none":
        pass
    else:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")
    return grad
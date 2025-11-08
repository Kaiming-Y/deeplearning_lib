# ============================================================
# log_cosh_loss.py
# 回归：Log-Cosh Loss（平滑版 L1）
# ============================================================
import numpy as np

def log_cosh_loss(y_pred, y_true, reduction="mean"):
    """
    Log-Cosh loss:
    L = mean( log(cosh(y_pred - y_true)) )

    比 MAE 平滑，比 MSE 对 outlier 更鲁棒。
    """
    diff = y_pred - y_true
    # 为避免溢出，使用稳定形式：
    # log(cosh(x)) ≈ |x| + log(1 + exp(-2|x|)) - log(2)
    abs_diff = np.abs(diff)
    loss = abs_diff + np.log(1.0 + np.exp(-2.0 * abs_diff)) - np.log(2.0)

    if reduction == "mean":
        return np.mean(loss)
    elif reduction == "sum":
        return np.sum(loss)
    elif reduction == "none":
        return loss
    else:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")
# ============================================================
# binary_cross_entropy_with_logits.py
# ============================================================
import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def binary_cross_entropy_with_logits(logits, y_true, eps=1e-12, reduction="mean"):
    """
    Binary cross entropy with logits:
    logits: (N, ...) 实数
    y_true: (N, ...) in {0,1}
    """
    # 为了数值稳定, 使用log-sum-exp变形也行，这里直接用稳定的形式：
    # BCE(logits, y) = max(logits,0) - logits*y + log(1+exp(-|logits|))
    x = logits
    y = y_true

    max_x = np.maximum(x, 0)
    # log(1 + exp(-|x|))
    log_term = np.log(1 + np.exp(-np.abs(x)))
    loss = max_x - x * y + log_term

    if reduction == "mean":
        return np.mean(loss)
    elif reduction == "sum":
        return np.sum(loss)
    elif reduction == "none":
        return loss
    else:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")

def binary_cross_entropy_with_logits_grad(logits, y_true, reduction="mean"):
    """
    dL/dlogits, 使用 sigmoid(logits) - y 的经典形式
    """
    x = logits
    y = y_true
    p = sigmoid(x)
    grad = p - y
    N = x.shape[0]
    if reduction == "mean":
        grad /= N
    elif reduction == "sum":
        pass
    elif reduction == "none":
        pass
    else:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")
    return grad
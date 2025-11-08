# ============================================================
# label_smoothing_ce.py
# ============================================================
import numpy as np
from cross_entropy_loss import softmax  # 你可以改成相对导入或复制函数

def label_smoothing_cross_entropy(scores, y_true, eps=0.1):
    """
    Cross-entropy with label smoothing.
    scores: (N, C)
    y_true: (N,)
    eps: smoothing factor
    """
    N, C = scores.shape
    probs = softmax(scores, axis=1)

    # 构造平滑后的目标分布
    y_onehot = np.zeros_like(probs)
    y_onehot[np.arange(N), y_true] = 1.0
    smoothed = (1.0 - eps) * y_onehot + eps / C

    log_probs = np.log(probs + 1e-12)
    loss = -np.sum(smoothed * log_probs, axis=1).mean()
    return loss

def label_smoothing_cross_entropy_grad(scores, y_true, eps=0.1):
    """
    dL/dscores for label smoothing.
    """
    N, C = scores.shape
    probs = softmax(scores, axis=1)
    y_onehot = np.zeros_like(probs)
    y_onehot[np.arange(N), y_true] = 1.0
    smoothed = (1.0 - eps) * y_onehot + eps / C

    grad = (probs - smoothed) / N
    return grad
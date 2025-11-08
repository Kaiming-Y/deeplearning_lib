import numpy as np
from .math_utils import softmax, safe_log

# --------- softmax + cross entropy ---------

def softmax_cross_entropy_forward(logits, y):
    """
    logits: (N, C)
    y: (N,) int labels 或 (N, C) one-hot
    返回: (loss, probs)
    """
    logits = np.asarray(logits)
    if y.ndim == 1:
        N = y.shape[0]
        probs = softmax(logits, axis=1)
        loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    else:
        N = y.shape[0]
        probs = softmax(logits, axis=1)
        loss = -np.sum(y * safe_log(probs)) / N
    return loss, probs


def softmax_cross_entropy_backward(probs, y):
    """
    给定 softmax 概率 probs 和标签 y，直接给出 d_logits
    probs: (N, C)
    y: (N,) int labels 或 (N, C) one-hot
    公式: dL/dz = (p - y) / N
    """
    N = probs.shape[0]
    if y.ndim == 1:
        y_onehot = np.zeros_like(probs)
        y_onehot[np.arange(N), y] = 1.0
    else:
        y_onehot = y
    dlogits = (probs - y_onehot) / N
    return dlogits


# --------- sigmoid + binary cross entropy ---------

def sigmoid_binary_ce_forward(logits, y):
    """
    logits: (N,)
    y: (N,) in {0,1}
    返回: (loss, probs)
    """
    logits = np.asarray(logits)
    y = np.asarray(y)
    probs = 1 / (1 + np.exp(-logits))
    eps = 1e-12
    loss = - (y * np.log(probs + eps) + (1 - y) * np.log(1 - probs + eps)).mean()
    return loss, probs


def sigmoid_binary_ce_backward(probs, y):
    """
    dL/dz = (p - y) / N
    """
    N = probs.shape[0]
    return (probs - y) / N
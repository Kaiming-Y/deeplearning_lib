# numpy_dl/norm_ops.py

import numpy as np

# ====================
# Layer Normalization
# ====================

def layer_norm(x, eps=1e-5):
    """
    不带可学习参数的 LayerNorm
    x: (..., D)
    返回: (x_hat, mean, var)
    """
    x = np.asarray(x)
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    x_hat = (x - mean) / np.sqrt(var + eps)
    return x_hat, mean, var


def layer_norm_affine(x, gamma, beta, eps=1e-5):
    """
    带 gamma/beta 的 LayerNorm（Transformer 中常见）
    x: (..., D)
    gamma, beta: (D,)
    """
    x_hat, mean, var = layer_norm(x, eps=eps)
    y = x_hat * gamma.reshape(*(1,) * (x_hat.ndim - 1), -1) + \
        beta.reshape(*(1,) * (x_hat.ndim - 1), -1)
    cache = (x_hat, gamma, beta, mean, var, eps)
    return y, cache


# ====================
# Group Normalization (for CNN)
# ====================

def group_norm(x, G, eps=1e-5):
    """
    x: (N, C, H, W)
    G: 分组数（如 C 的约数 32、16 等）
    返回: (x_hat, mean, var)
    """
    N, C, H, W = x.shape
    assert C % G == 0, "C must be divisible by G"
    x = x.reshape(N, G, C // G, H, W)
    mean = x.mean(axis=(2, 3, 4), keepdims=True)
    var = x.var(axis=(2, 3, 4), keepdims=True)
    x_hat = (x - mean) / np.sqrt(var + eps)
    x_hat = x_hat.reshape(N, C, H, W)
    return x_hat, mean, var


# ====================
# 正则化 / Label Smoothing
# ====================

def l2_regularization(params, weight_decay):
    """
    params: list/tuple of ndarray
    返回 L2 正则项: weight_decay * sum ||W||^2
    """
    reg = 0.0
    for p in params:
        reg += np.sum(p * p)
    return weight_decay * reg


def l1_regularization(params, weight_decay):
    """
    L1 正则项
    """
    reg = 0.0
    for p in params:
        reg += np.sum(np.abs(p))
    return weight_decay * reg


def label_smoothing(y, num_classes, smoothing=0.1):
    """
    y: (N,) int labels
    返回 y_smooth: (N, C) with (1 - eps) on true class, eps/(C-1) on others
    """
    N = y.shape[0]
    eps = smoothing
    y_smooth = np.full((N, num_classes), eps / (num_classes - 1), dtype=float)
    y_smooth[np.arange(N), y] = 1.0 - eps
    return y_smooth
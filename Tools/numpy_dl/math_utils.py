import numpy as np


def logsumexp(x, axis=None, keepdims=False):
    """
    numerically stable log(sum(exp(x)))
    """
    x = np.asarray(x)
    max_x = np.max(x, axis=axis, keepdims=True)
    out = np.log(np.sum(np.exp(x - max_x), axis=axis, keepdims=True)) + max_x
    if not keepdims and axis is not None:
        out = np.squeeze(out, axis=axis)
    return out


def softmax(x, axis=-1):
    """
    Stable softmax
    """
    x = np.asarray(x)
    x = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def sigmoid(x):
    """
    Stable sigmoid
    """
    x = np.asarray(x)
    out = np.empty_like(x, dtype=float)
    pos_mask = x >= 0
    neg_mask = ~pos_mask

    out[pos_mask] = 1.0 / (1.0 + np.exp(-x[pos_mask]))
    exp_x = np.exp(x[neg_mask])
    out[neg_mask] = exp_x / (1.0 + exp_x)
    return out


def safe_log(x, eps=1e-12):
    x = np.asarray(x)
    return np.log(np.clip(x, eps, None))


def normalize_minmax(x, axis=None, eps=1e-12):
    x = np.asarray(x)
    min_x = np.min(x, axis=axis, keepdims=True)
    max_x = np.max(x, axis=axis, keepdims=True)
    return (x - min_x) / (max_x - min_x + eps)


def standardize(x, axis=0, eps=1e-12):
    """
    标准化：返回 (标准化结果, 均值, 标准差)
    """
    x = np.asarray(x)
    mean = np.mean(x, axis=axis, keepdims=True)
    std = np.std(x, axis=axis, keepdims=True)
    return (x - mean) / (std + eps), mean, std


def clip_gradients(grads, max_norm):
    """
    将梯度按整体 L2 范数裁剪到 max_norm 以内
    grads: list/tuple/ndarray of gradients
    """
    flat = np.concatenate([g.ravel() for g in grads])
    norm = np.linalg.norm(flat)
    if norm <= max_norm or norm == 0:
        return grads
    scale = max_norm / norm
    return [g * scale for g in grads]


def polynomial_features(x, degree=2, include_bias=True):
    """
    一维输入的简单多项式特征扩展: [x] -> [1, x, x^2, ...]
    """
    x = np.asarray(x).reshape(-1, 1)
    feats = [x ** d for d in range(1, degree + 1)]
    if include_bias:
        feats = [np.ones_like(x)] + feats
    return np.concatenate(feats, axis=1)
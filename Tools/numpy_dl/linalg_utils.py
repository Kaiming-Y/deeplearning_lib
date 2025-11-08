import numpy as np


def l2_norm(x, axis=None, keepdims=False, eps=1e-12):
    x = np.asarray(x)
    norm = np.sqrt(np.sum(x ** 2, axis=axis, keepdims=keepdims) + eps)
    return norm


def normalize_vectors(x, axis=-1, eps=1e-12):
    """
    将向量归一化到单位长度
    """
    x = np.asarray(x)
    norm = l2_norm(x, axis=axis, keepdims=True, eps=eps)
    return x / norm


def cosine_similarity(a, b, axis=-1, eps=1e-12):
    """
    a, b: shape (..., d)
    """
    a = np.asarray(a)
    b = np.asarray(b)
    num = np.sum(a * b, axis=axis)
    denom = l2_norm(a, axis=axis) * l2_norm(b, axis=axis)
    return num / (denom + eps)


def batched_matmul(A, B):
    """
    A: (B, n, m), B: (B, m, p) -> (B, n, p)
    """
    return np.matmul(A, B)


def add_bias(x, bias):
    """
    x: (N, D)
    bias: (D,)
    """
    return x + bias.reshape(1, -1)
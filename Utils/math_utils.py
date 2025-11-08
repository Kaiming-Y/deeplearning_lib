import numpy as np


def logsumexp(a, axis=None, keepdims=False):
    m = np.max(a, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    if not keepdims:
        res = np.squeeze(res, axis=axis)
    return res

def softmax(x, axis=-1):
    """
    Stable softmax
    """
    x = np.asarray(x)
    x = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def safe_log(x, eps=1e-12):
    x = np.asarray(x)
    return np.log(np.clip(x, eps, None))
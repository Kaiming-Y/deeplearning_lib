# ============================================================
# cross_entropy_loss.py  (multiclass, softmax)
# ============================================================
import numpy as np

def softmax(scores, axis=1):
    """
    数值稳定 softmax
    scores: (N, C)
    """
    shifted = scores - np.max(scores, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)

def cross_entropy_loss(scores, y_true, eps=1e-12):
    """
    Multiclass cross-entropy with softmax.
    scores: (N, C) 未归一化的分数 (logits)
    y_true: (N,) int, 正确类别索引
    返回: loss, probs
    """
    probs = softmax(scores, axis=1)
    N = scores.shape[0]
    correct_log_probs = -np.log(probs[np.arange(N), y_true] + eps)
    loss = np.mean(correct_log_probs)
    return loss, probs

def cross_entropy_grad(scores, y_true):
    """
    对 scores 的梯度 dL/dscores （常用公式: probs - one_hot）
    """
    N, C = scores.shape
    probs = softmax(scores, axis=1)
    grad = probs
    grad[np.arange(N), y_true] -= 1.0
    grad /= N
    return grad

def cross_entropy_loss_time(scores, y_true, eps=1e-12):
    """
    序列版 CE：
    scores: (N, T, C)
    y_true: (N, T)
    返回: loss, probs
    """
    N, T, C = scores.shape
    scores_flat = scores.reshape(-1, C)
    y_flat = y_true.reshape(-1)
    probs_flat = softmax(scores_flat, axis=1)
    loss = -np.log(probs_flat[np.arange(N * T), y_flat] + eps).mean()
    probs = probs_flat.reshape(N, T, C)
    return loss, probs


def cross_entropy_grad_time(scores, y_true):
    """
    序列版 CE 梯度：
    scores: (N,T,C), y_true: (N,T)
    返回: dL/dscores，形状同 scores
    """
    N, T, C = scores.shape
    scores_flat = scores.reshape(-1, C)
    y_flat = y_true.reshape(-1)
    grad_flat = cross_entropy_grad(scores_flat, y_flat)  # (N*T,C)
    grad = grad_flat.reshape(N, T, C)
    return grad
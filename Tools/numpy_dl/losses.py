import numpy as np
from .math_utils import safe_log, softmax
from .activations import log_softmax

# ========== 回归类损失 ==========

def mse_loss(y_pred, y_true, reduction="mean"):
    """
    y_pred, y_true: shape (N, ...) 
    """
    diff = y_pred - y_true
    loss = np.sum(diff ** 2, axis=None)
    if reduction == "mean":
        loss /= y_pred.shape[0]
    return loss


def mae_loss(y_pred, y_true, reduction="mean"):
    diff = np.abs(y_pred - y_true)
    loss = np.sum(diff, axis=None)
    if reduction == "mean":
        loss /= y_pred.shape[0]
    return loss


# ========== 分类类损失 ==========

def binary_cross_entropy(p, y, eps=1e-12, reduction="mean"):
    """
    p: predicted probability in [0,1], shape (N,)
    y: labels in {0,1}, shape (N,)
    """
    p = np.clip(p, eps, 1 - eps)
    y = np.asarray(y)
    loss = - (y * np.log(p) + (1 - y) * np.log(1 - p))
    if reduction == "mean":
        return np.mean(loss)
    return np.sum(loss)


def binary_cross_entropy_with_logits(logits, y, eps=1e-12, reduction="mean"):
    """
    logits: raw scores (N,)
    y: {0,1}
    """
    # stable: BCE(logits) = max(0,x) - x*y + log(1 + exp(-|x|))
    x = np.asarray(logits)
    y = np.asarray(y)
    max_x = np.maximum(x, 0)
    loss = max_x - x * y + np.log1p(np.exp(-np.abs(x)))
    if reduction == "mean":
        return np.mean(loss)
    return np.sum(loss)


def cross_entropy_from_probs(p, y, eps=1e-12, reduction="mean"):
    """
    p: probability, shape (N, C)
    y: labels, shape (N,) or one-hot (N, C)
    """
    p = np.clip(p, eps, 1 - eps)
    if y.ndim == 1:
        log_p = safe_log(p[np.arange(len(y)), y])
        loss = -log_p
    else:
        log_p = safe_log(p)
        loss = -np.sum(y * log_p, axis=1)
    if reduction == "mean":
        return np.mean(loss)
    return np.sum(loss)


def cross_entropy_from_logits(logits, y, reduction="mean"):
    """
    logits: (N, C)
    y: labels, shape (N,) or one-hot (N, C)
    """
    log_p = log_softmax(logits, axis=1)
    if y.ndim == 1:
        loss = -log_p[np.arange(len(y)), y]
    else:
        loss = -np.sum(y * log_p, axis=1)
    if reduction == "mean":
        return np.mean(loss)
    return np.sum(loss)


# ========== hinge / SVM ==========

def multiclass_hinge_loss(scores, y, delta=1.0, reduction="mean"):
    """
    Crammer-Singer hinge loss.
    scores: (N, C)
    y: (N,) int
    """
    N, C = scores.shape
    correct_scores = scores[np.arange(N), y].reshape(-1, 1)
    margins = np.maximum(0, scores - correct_scores + delta)
    margins[np.arange(N), y] = 0
    loss = np.sum(margins)
    if reduction == "mean":
        loss /= N
    return loss


# ========== KL 散度 ==========

def kl_divergence(p, q, eps=1e-12, reduction="mean"):
    """
    KL(p || q)
    p, q: (N, C) probability
    """
    p = np.clip(p, eps, 1)
    q = np.clip(q, eps, 1)
    loss = np.sum(p * (np.log(p) - np.log(q)), axis=1)
    if reduction == "mean":
        return np.mean(loss)
    return np.sum(loss)
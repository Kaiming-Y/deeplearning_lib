# ============================================================
# tversky_loss_binary.py
# 分割：Tversky / Focal Tversky Loss
# ============================================================
import numpy as np

def tversky_loss_binary(pred, target, alpha=0.7, beta=0.3, eps=1e-6):
    """
    Tversky loss (二分类分割)：
    T = TP / (TP + alpha*FP + beta*FN)
    L = 1 - T
    """
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)

    TP = np.sum(pred_flat * target_flat, axis=1)
    FP = np.sum(pred_flat * (1 - target_flat), axis=1)
    FN = np.sum((1 - pred_flat) * target_flat, axis=1)

    tversky = (TP + eps) / (TP + alpha * FP + beta * FN + eps)
    loss = 1.0 - tversky
    return np.mean(loss)

def focal_tversky_loss_binary(pred, target, alpha=0.7, beta=0.3, gamma=0.75, eps=1e-6):
    """
    Focal Tversky Loss:
    L = (1 - T)^gamma
    """
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)

    TP = np.sum(pred_flat * target_flat, axis=1)
    FP = np.sum(pred_flat * (1 - target_flat), axis=1)
    FN = np.sum((1 - pred_flat) * target_flat, axis=1)

    tversky = (TP + eps) / (TP + alpha * FP + beta * FN + eps)
    loss = (1.0 - tversky) ** gamma
    return np.mean(loss)
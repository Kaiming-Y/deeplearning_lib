# ============================================================
# dice_loss_binary.py
# ============================================================
import numpy as np

def dice_loss_binary(pred, target, eps=1e-6):
    """
    Binary Dice loss, 常用于二分类分割.
    pred: (N, H, W) 或 (N, ...) 预测概率 in [0,1]
    target: 同 shape, 0/1
    """
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)

    intersection = np.sum(pred_flat * target_flat, axis=1)
    union = np.sum(pred_flat, axis=1) + np.sum(target_flat, axis=1)

    dice = (2.0 * intersection + eps) / (union + eps)
    loss = 1.0 - dice
    return np.mean(loss)
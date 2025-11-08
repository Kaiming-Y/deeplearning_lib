# ============================================================
# iou_loss_binary.py
# 分割：IoU (Jaccard) Loss for Binary Segmentation
# ============================================================
import numpy as np

def iou_loss_binary(pred, target, eps=1e-6):
    """
    Binary IoU (Jaccard) loss.
    pred: (N, H, W) 或 (N, ...) 预测概率 ∈ [0,1]
    target: 同 shape, 0/1
    """
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)

    intersection = np.sum(pred_flat * target_flat, axis=1)
    union = np.sum(pred_flat, axis=1) + np.sum(target_flat, axis=1) - intersection

    iou = (intersection + eps) / (union + eps)
    loss = 1.0 - iou
    return np.mean(loss)
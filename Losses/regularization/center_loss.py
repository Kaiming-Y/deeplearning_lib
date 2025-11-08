# ============================================================
# center_loss.py
# 用于人脸识别等：约束类内特征靠近类中心
# ============================================================
import numpy as np

def center_loss(features, labels, centers, alpha=0.5, reduction="mean"):
    """
    Center Loss:
    L = 0.5 * sum ||x_i - c_{y_i}||^2

    features: (N, D)
    labels:   (N,) int
    centers:  (num_classes, D) 可训练参数（在 optimizer 中更新）
    alpha:    更新中心时的步长（若你写更新逻辑）
    """
    N, D = features.shape
    c = centers[labels]  # (N, D)
    diff = features - c
    loss = 0.5 * np.sum(diff ** 2, axis=1)  # (N,)

    if reduction == "mean":
        return np.mean(loss)
    elif reduction == "sum":
        return np.sum(loss)
    elif reduction == "none":
        return loss
    else:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")

def update_centers(features, labels, centers, alpha=0.5):
    """
    简单的中心更新规则（可选）：
    c_y <- c_y - alpha * (c_y - x_i) / (1 + count_y)
    这里给一个最简单版本（没做 count 平均），方便你考试写思路。
    """
    for i in range(features.shape[0]):
        y = labels[i]
        centers[y] = centers[y] - alpha * (centers[y] - features[i])
    return centers
# ============================================================
# tv_loss.py
# 图像：Total Variation Loss（平滑图像）
# ============================================================
import numpy as np

def total_variation_loss(img, reduction="mean"):
    """
    Total Variation loss:
    L = sum |I_{i+1,j} - I_{i,j}| + |I_{i,j+1} - I_{i,j}|
    img: (N, C, H, W) 或 (N, H, W) 或单图 (H, W, C)，这里假设 (N, C, H, W)
    """
    if img.ndim == 3:
        # 假设 (C,H,W)，扩一个 batch 维
        img = img[None, ...]

    N = img.shape[0]
    # 垂直差分
    dy = img[:, :, 1:, :] - img[:, :, :-1, :]
    # 水平差分
    dx = img[:, :, :, 1:] - img[:, :, :, :-1]

    loss = np.abs(dx).sum() + np.abs(dy).sum()
    if reduction == "mean":
        return loss / N
    elif reduction == "sum":
        return loss
    else:
        return loss
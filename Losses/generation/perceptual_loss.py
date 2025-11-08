# ============================================================
# perceptual_loss.py
# 感知损失：假设你已经提取好了特征
# ============================================================
import numpy as np

def perceptual_loss(features_pred, features_target, reduction="mean"):
    """
    Perceptual loss:
    特征空间中的 MSE。
    features_pred, features_target: list[np.ndarray] 或 np.ndarray
        - 若是 list: 每层一个特征 (N, C_l, H_l, W_l)
        - 若是 array: (N, C, H, W)
    """
    def _mse(a, b):
        return np.mean((a - b) ** 2)

    if isinstance(features_pred, list):
        assert len(features_pred) == len(features_target)
        losses = []
        for fp, ft in zip(features_pred, features_target):
            losses.append(_mse(fp, ft))
        loss = np.sum(losses)
    else:
        loss = _mse(features_pred, features_target)

    if reduction == "mean":
        return loss
    elif reduction == "sum":
        return loss * features_pred.shape[0]
    else:
        return loss
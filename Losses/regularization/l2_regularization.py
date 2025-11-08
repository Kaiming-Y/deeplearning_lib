# ============================================================
# l2_regularization.py
# ============================================================
import numpy as np

def l2_reg(W, lam=1e-4):
    """
    L2 regularization / weight decay: lam * ||W||_2^2
    """
    return lam * np.sum(W * W)
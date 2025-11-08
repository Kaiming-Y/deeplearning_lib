# ============================================================
# l1_regularization.py
# ============================================================
import numpy as np

def l1_reg(W, lam=1e-4):
    """
    L1 regularization term: lam * ||W||_1
    直接加到总 loss 上即可。
    """
    return lam * np.sum(np.abs(W))
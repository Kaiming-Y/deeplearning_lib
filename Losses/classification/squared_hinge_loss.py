# ============================================================
# squared_hinge_loss.py
# ============================================================
import numpy as np

def squared_hinge_loss(scores, y_true, delta=1.0):
    """
    squared hinge loss: max(0, margin)^2
    这里沿用 multiclass SVM 的形式.
    """
    N, C = scores.shape
    correct_scores = scores[np.arange(N), y_true][:, None]
    margins = np.maximum(0.0, scores - correct_scores + delta)
    margins[np.arange(N), y_true] = 0.0
    loss = np.sum(margins ** 2) / N
    return loss
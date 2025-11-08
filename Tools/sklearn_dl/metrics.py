from typing import Optional, List, Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    top_k_accuracy_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    average_precision_score,
)


# ============ 分类指标 ============

def classification_report_sklearn(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Optional[List[str]] = None,
    digits: int = 4,
) -> str:
    """
    返回 sklearn 的 classification_report 字符串，
    可以 print，也可以写到日志。
    """
    report = classification_report(
        y_true, y_pred,
        target_names=target_names,
        digits=digits,
    )
    return report


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    normalize: Optional[str] = None,
) -> np.ndarray:
    """
    封装 confusion_matrix。
    normalize: None / "true" / "pred" / "all"
    """
    return confusion_matrix(y_true, y_pred, normalize=normalize)


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return accuracy_score(y_true, y_pred)


def topk_accuracy_sklearn(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    k: int = 5,
) -> float:
    """
    y_proba: (N, C) 的预测概率或 logits。
    """
    return top_k_accuracy_score(y_true, y_proba, k=k)


def roc_auc_prc_report(
    y_true: np.ndarray,
    y_score: np.ndarray,
    average: str = "macro",
) -> Dict[str, float]:
    """
    针对二分类或多分类的 ROC AUC & PRC AUC 报告。
    y_score: 可以是 prob or score，shape (N,) 或 (N, C)

    返回 dict: {"roc_auc": ..., "prc_auc": ...}
    """
    # 对二分类情况：如果是 (N,) 或 (N,1)，直接用
    if y_score.ndim == 1 or y_score.shape[1] == 1:
        y_score_use = y_score.ravel()
        roc_auc = roc_auc_score(y_true, y_score_use)
        prc_auc = average_precision_score(y_true, y_score_use)
    else:
        # 多分类：用 one-vs-rest 的 macro average
        roc_auc = roc_auc_score(y_true, y_score, multi_class="ovr", average=average)
        prc_auc = average_precision_score(y_true, y_score, average=average)

    return {"roc_auc": float(roc_auc), "prc_auc": float(prc_auc)}


# ============ 回归指标 ============

def regression_report_sklearn(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """
    回归常见指标：MSE / RMSE / MAE / R^2
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
    }
from typing import Tuple

import numpy as np
from scipy import stats


def zscore_normalize(
    X: np.ndarray,
    axis: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    用 z-score 归一化 X: (X - mean) / std

    返回:
        X_norm, mean, std
    方便你把 mean/std 存下来，对 val/test 用同样的参数。
    """
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=axis, keepdims=True)
    std = X.std(axis=axis, ddof=0, keepdims=True)
    std_safe = np.where(std == 0.0, 1.0, std)

    X_norm = (X - mean) / std_safe

    # 去掉 keepdims 维度，只保留统计用
    mean_flat = np.squeeze(mean, axis=axis)
    std_flat = np.squeeze(std_safe, axis=axis)

    return X_norm, mean_flat, std_flat


def compute_pearsonr(
    x: np.ndarray,
    y: np.ndarray,
) -> Tuple[float, float]:
    """
    计算 Pearson 相关系数及其 p-value。

    返回: (r, p_value)
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()

    r, p = stats.pearsonr(x, y)
    return float(r), float(p)


def confidence_interval_mean(
    x: np.ndarray,
    confidence: float = 0.95,
) -> Tuple[float, float, float]:
    """
    对一维样本 x，计算均值的置信区间（t 分布）。

    返回: (mean, lower, upper)
    """
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    if n < 2:
        raise ValueError("样本数至少需要 2 才能计算置信区间")

    mean = x.mean()
    std = x.std(ddof=1)
    se = std / np.sqrt(n)

    alpha = 1.0 - confidence
    # t 分布临界值
    t_crit = stats.t.ppf(1.0 - alpha / 2.0, df=n - 1)

    margin = t_crit * se
    lower = mean - margin
    upper = mean + margin

    return float(mean), float(lower), float(upper)
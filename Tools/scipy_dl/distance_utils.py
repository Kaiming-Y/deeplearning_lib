from typing import Optional

import numpy as np
from scipy.spatial import distance


def pairwise_distances(
    X1: np.ndarray,
    X2: Optional[np.ndarray] = None,
    metric: str = "euclidean",
) -> np.ndarray:
    """
    计算两组样本间的两两距离（cdist 或 pdist）。

    X1: (N1, D)
    X2: (N2, D) 或 None（若 None，则返回 pdist 的方阵形式）

    metric: "euclidean", "cosine", "cityblock", "minkowski", ...
    """
    X1 = np.asarray(X1, dtype=float)
    if X2 is None:
        # pdist 返回压缩形式，需要转方阵
        dists = distance.squareform(distance.pdist(X1, metric=metric))
    else:
        X2 = np.asarray(X2, dtype=float)
        dists = distance.cdist(X1, X2, metric=metric)
    return dists


def knn_distances(
    X_train: np.ndarray,
    X_test: np.ndarray,
    metric: str = "euclidean",
) -> np.ndarray:
    """
    专门用于 kNN 的距离矩阵计算：
    返回 dists: (N_test, N_train)
    """
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    dists = distance.cdist(X_test, X_train, metric=metric)
    return dists


def knn_predict_from_distances(
    dists: np.ndarray,
    y_train: np.ndarray,
    k: int = 5,
) -> np.ndarray:
    """
    已知 train label 和 (N_test, N_train) 的距离矩阵，做最简单的 kNN 预测（多数表决）。

    dists  : (N_test, N_train)
    y_train: (N_train,)
    返回 y_pred: (N_test,)

    对于 tie，简单地选 label 最小的那个。
    """
    dists = np.asarray(dists)
    y_train = np.asarray(y_train)

    N_test, N_train = dists.shape
    assert N_train == len(y_train), "dists 的列数必须等于 y_train 长度"

    k = max(1, min(k, N_train))

    # 找每个测试样本距离最近的 k 个索引
    idx_sort = np.argsort(dists, axis=1)  # (N_test, N_train)
    knn_idx = idx_sort[:, :k]             # (N_test, k)

    y_pred = np.zeros(N_test, dtype=y_train.dtype)

    for i in range(N_test):
        neighbors = y_train[knn_idx[i]]  # (k,)
        # 统计频数
        vals, counts = np.unique(neighbors, return_counts=True)
        # 找到频数最大的 label；若有并列，np.argmax 会返回第一个（对应最小的 label）
        y_pred[i] = vals[np.argmax(counts)]

    return y_pred
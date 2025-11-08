import numpy as np


def train_val_test_split(X, y, val_ratio=0.1, test_ratio=0.1,
                         shuffle=True, seed=None):
    """
    与 data_utils 里的类似，但这里不依赖 rng 对象，直接用 seed。
    适合在传统 ML 流程中快速调用。
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random

    N = X.shape[0]
    assert val_ratio + test_ratio < 1.0, "val_ratio + test_ratio must < 1"
    indices = np.arange(N)
    if shuffle:
        rng.shuffle(indices)

    n_test = int(N * test_ratio)
    n_val = int(N * val_ratio)
    n_train = N - n_val - n_test

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    return (X[train_idx], y[train_idx],
            X[val_idx], y[val_idx],
            X[test_idx], y[test_idx])


def kfold_indices(n_samples, k=5, shuffle=True, seed=None):
    """
    生成 K-fold 的 train/val 索引列表。
    返回: folds = [(train_idx, val_idx), ...] 共 k 项
    """
    assert k >= 2
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random

    indices = np.arange(n_samples)
    if shuffle:
        rng.shuffle(indices)

    folds = np.array_split(indices, k)
    results = []

    for i in range(k):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        results.append((train_idx, val_idx))

    return results
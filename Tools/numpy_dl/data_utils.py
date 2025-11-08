import numpy as np
from .ops.nn_ops import one_hot as one_hot_encode


def train_val_split(X, y, val_ratio=0.2, shuffle=True, rng=None):
    if rng is None:
        rng = np.random
    N = X.shape[0]
    indices = np.arange(N)
    if shuffle:
        rng.shuffle(indices)
    split = int(N * (1.0 - val_ratio))
    train_idx = indices[:split]
    val_idx = indices[split:]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def batch_iterator(X, y=None, batch_size=32, shuffle=True, rng=None):
    if rng is None:
        rng = np.random
    N = X.shape[0]
    indices = np.arange(N)
    if shuffle:
        rng.shuffle(indices)
    for start in range(0, N, batch_size):
        end = start + batch_size
        batch_idx = indices[start:end]
        if y is None:
            yield X[batch_idx]
        else:
            yield X[batch_idx], y[batch_idx]
            

def shuffle_in_unison(X, y=None, rng=None):
    """
    同步打乱 X 和 y（如果 y 不为 None）
    X: (N, ...) ndarray
    y: (N,) 或 (N, ...) ndarray 或 None
    返回: (X_shuffled, y_shuffled or None)
    """
    if rng is None:
        rng = np.random
    N = X.shape[0]
    indices = np.arange(N)
    rng.shuffle(indices)
    X_shuffled = X[indices]
    if y is not None:
        y_shuffled = y[indices]
        return X_shuffled, y_shuffled
    return X_shuffled, None


def train_val_split(X, y, val_ratio=0.2, shuffle=True, rng=None):
    """
    简单 train / val 划分。
    """
    if rng is None:
        rng = np.random
    N = X.shape[0]
    indices = np.arange(N)
    if shuffle:
        rng.shuffle(indices)
    split = int(N * (1.0 - val_ratio))
    train_idx = indices[:split]
    val_idx = indices[split:]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def train_val_test_split(X, y, val_ratio=0.1, test_ratio=0.1,
                         shuffle=True, rng=None):
    """
    划分 train/val/test 三个子集。
    """
    if rng is None:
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

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    return (X_train, y_train, X_val, y_val, X_test, y_test)


def batch_iterator(X, y=None, batch_size=32,
                   shuffle=True, drop_last=False, rng=None):
    """
    通用 batch 迭代器。
    X: (N, ...) 或 tuple/list of arrays，要求第 0 维是 batch 维
    y: (N, ...) 或 None
    drop_last: True 时丢弃最后不足 batch_size 的 batch
    """
    if rng is None:
        rng = np.random

    if isinstance(X, (list, tuple)):
        N = X[0].shape[0]
    else:
        N = X.shape[0]

    indices = np.arange(N)
    if shuffle:
        rng.shuffle(indices)

    for start in range(0, N, batch_size):
        end = start + batch_size
        if end > N and drop_last:
            break
        batch_idx = indices[start:end]

        if isinstance(X, (list, tuple)):
            X_batch = [x[batch_idx] for x in X]
        else:
            X_batch = X[batch_idx]

        if y is None:
            yield X_batch
        else:
            y_batch = y[batch_idx]
            yield X_batch, y_batch


def to_one_hot(y, num_classes):
    """
    简单 one-hot 包装函数。
    """
    return one_hot_encode(y, num_classes=num_classes)


def compute_class_weights(y, num_classes=None, smoothing=0.0):
    """
    计算类别权重（用于处理类别不平衡）。
    y: (N,) int labels
    返回: (C,) ndarray，权重与 1/freq 成正比，可选 smoothing。
    """
    y = np.asarray(y, dtype=int)
    if num_classes is None:
        num_classes = int(y.max()) + 1
    counts = np.bincount(y, minlength=num_classes).astype(float)
    counts[counts == 0] = 1.0  # 避免除 0
    inv_freq = 1.0 / counts
    weights = inv_freq / inv_freq.sum() * num_classes  # 归一化一下

    if smoothing > 0:
        weights = (1.0 - smoothing) * weights + smoothing * 1.0

    return weights
from typing import Tuple, Optional, List

import numpy as np
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder


def split_train_val_test_sklearn(
    X: np.ndarray,
    y: np.ndarray,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    stratify: bool = True,
    random_state: int = 42,
):
    """
    使用 sklearn 的 train_test_split 做 train/val/test 拆分。

    返回:
        X_train, y_train, X_val, y_val, X_test, y_test
    """
    assert val_ratio >= 0 and test_ratio >= 0 and val_ratio + test_ratio < 1.0

    strat = y if stratify else None

    # 先划分出 test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=test_ratio,
        stratify=strat,
        random_state=random_state,
    )

    # 再从 temp 里划分 val
    val_ratio_temp = val_ratio / (1.0 - test_ratio)
    strat_temp = y_temp if stratify else None

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_ratio_temp,
        stratify=strat_temp,
        random_state=random_state,
    )

    return X_train, y_train, X_val, y_val, X_test, y_test


def kfold_indices(
    n_samples: int,
    k: int = 5,
    shuffle: bool = True,
    random_state: int = 42,
):
    """
    简单 KFold：返回 [(train_idx, val_idx), ...]
    """
    kf = KFold(n_splits=k, shuffle=shuffle, random_state=random_state)
    folds = []
    for train_idx, val_idx in kf.split(np.arange(n_samples)):
        folds.append((train_idx, val_idx))
    return folds


def stratified_kfold_indices(
    y: np.ndarray,
    k: int = 5,
    shuffle: bool = True,
    random_state: int = 42,
):
    """
    StratifiedKFold：按标签分布划分。
    返回 [(train_idx, val_idx), ...]
    """
    skf = StratifiedKFold(
        n_splits=k, shuffle=shuffle, random_state=random_state
    )
    folds = []
    for train_idx, val_idx in skf.split(np.zeros_like(y), y):
        folds.append((train_idx, val_idx))
    return folds


# ======================
# 预处理 / 标准化 / MinMax
# ======================

def make_standard_scaler() -> StandardScaler:
    return StandardScaler()


def make_minmax_scaler() -> MinMaxScaler:
    return MinMaxScaler()


def fit_transform_standard(
    X_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    X_test: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], StandardScaler]:
    """
    对 train/val/test 做同一个 StandardScaler。
    返回: X_train_scaled, X_val_scaled, X_test_scaled, scaler
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    X_val_scaled = scaler.transform(X_val) if X_val is not None else None
    X_test_scaled = scaler.transform(X_test) if X_test is not None else None

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def fit_transform_minmax(
    X_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    X_test: Optional[np.ndarray] = None,
    feature_range=(0.0, 1.0),
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], MinMaxScaler]:
    """
    同理，只是换成 MinMaxScaler。
    """
    scaler = MinMaxScaler(feature_range=feature_range)
    X_train_scaled = scaler.fit_transform(X_train)

    X_val_scaled = scaler.transform(X_val) if X_val is not None else None
    X_test_scaled = scaler.transform(X_test) if X_test is not None else None

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


# ======================
# One-Hot 编码
# ======================

def one_hot_encode_sklearn(
    X_cat: np.ndarray,
    categories: Optional[List[List]] = None,
    drop: Optional[str] = None,
):
    """
    使用 sklearn 的 OneHotEncoder 对类别特征做编码。
    X_cat: (N, C_cat) 的 ndarray / DataFrame.values

    返回: X_encoded, encoder
    """
    encoder = OneHotEncoder(
        categories=categories,
        drop=drop,
        sparse=False,
        handle_unknown="ignore",
    )
    X_encoded = encoder.fit_transform(X_cat)
    return X_encoded, encoder
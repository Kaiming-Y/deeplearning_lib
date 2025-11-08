# pandas_dl/sklearn_bridge.py

from typing import Tuple, Optional, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .preprocess import df_fill_na, df_one_hot_encode


def df_to_Xy(
    df: pd.DataFrame,
    target_col: str,
) -> Tuple[np.ndarray, np.ndarray, list]:
    """
    将 DataFrame 拆分成 (X, y, feature_cols)：
        X: (N, D) numpy 数组
        y: (N,) numpy 数组
        feature_cols: 特征列名列表
    """
    y = df[target_col].values
    X = df.drop(columns=[target_col])
    feature_cols = X.columns.tolist()
    X_values = X.values

    return X_values, y, feature_cols


def df_to_sklearn_dataset(
    df: pd.DataFrame,
    target_col: str,
    one_hot_cat: bool = True,
    fillna: bool = True,
    fillna_strategy: str = "mean",
) -> Tuple[np.ndarray, np.ndarray, list]:
    """
    将 DataFrame 直接整理成 sklearn 可以用的 (X, y)，可选：
        - 填补缺失值
        - 对类别特征做 One-Hot
    返回: X, y, feature_cols
    """
    df_proc = df.copy()

    if fillna:
        df_proc = df_fill_na(df_proc, strategy=fillna_strategy)

    if one_hot_cat:
        df_proc = df_one_hot_encode(df_proc, cat_cols=None, drop_first=False)

    X, y, feature_cols = df_to_Xy(df_proc, target_col=target_col)
    return X, y, feature_cols


def df_train_val_test_split(
    df_or_path: Union[pd.DataFrame, str],
    target_col: str,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    stratify: bool = True,
    random_state: int = 42,
    one_hot_cat: bool = True,
    fillna: bool = True,
    fillna_strategy: str = "mean",
    **read_csv_kwargs,
):
    """
    从 DataFrame 或 CSV 路径出发，一步到位拿到：
        (X_train, y_train,
         X_val,   y_val,
         X_test,  y_test)

    内部会：
      - 可选从 CSV 读入
      - 填补缺失 + one-hot（如果需要）
      - 用 sklearn 的 train_test_split 做 train/val/test 划分（可 stratify）
    """
    if isinstance(df_or_path, str):
        import pandas as pd
        df = pd.read_csv(df_or_path, **read_csv_kwargs)
    else:
        df = df_or_path.copy()

    # 先做预处理
    X, y, feature_cols = df_to_sklearn_dataset(
        df,
        target_col=target_col,
        one_hot_cat=one_hot_cat,
        fillna=fillna,
        fillna_strategy=fillna_strategy,
    )

    strat = y if stratify else None

    # 先划分 test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=test_ratio,
        stratify=strat,
        random_state=random_state,
    )

    val_ratio_temp = val_ratio / (1.0 - test_ratio)
    strat_temp = y_temp if stratify else None

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_ratio_temp,
        stratify=strat_temp,
        random_state=random_state,
    )

    return (
        X_train, y_train,
        X_val,   y_val,
        X_test,  y_test,
        feature_cols,
    )
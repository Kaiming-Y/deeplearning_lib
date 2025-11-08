from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


def df_fill_na(
    df: pd.DataFrame,
    strategy: str = "mean",
) -> pd.DataFrame:
    """
    按列填补缺失值，返回一个新的 DataFrame。

    strategy:
        - "mean"         : 数值列用均值；非数值列用众数
        - "median"       : 数值列用中位数；非数值列用众数
        - "most_frequent": 所有列都用众数
        - "zero"         : 所有列缺失值填 0
        - "none"         : 不做任何填补，返回原数据的拷贝
    """
    df = df.copy()

    if strategy == "none":
        return df

    num_cols = df.select_dtypes(include=[np.number]).columns
    cat_cols = df.columns.difference(num_cols)

    if strategy in ("mean", "median"):
        if strategy == "mean":
            num_fill_values = df[num_cols].mean()
        else:
            num_fill_values = df[num_cols].median()

        df[num_cols] = df[num_cols].fillna(num_fill_values)

        # 非数值列用众数
        for col in cat_cols:
            if df[col].isna().any():
                mode = df[col].mode(dropna=True)
                if not mode.empty:
                    fill_value = mode.iloc[0]
                else:
                    fill_value = ""
                df[col] = df[col].fillna(fill_value)

    elif strategy == "most_frequent":
        for col in df.columns:
            if df[col].isna().any():
                mode = df[col].mode(dropna=True)
                if not mode.empty:
                    fill_value = mode.iloc[0]
                else:
                    fill_value = 0 if col in num_cols else ""
                df[col] = df[col].fillna(fill_value)

    elif strategy == "zero":
        df = df.fillna(0)

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return df


def df_one_hot_encode(
    df: pd.DataFrame,
    cat_cols: Optional[List[str]] = None,
    drop_first: bool = False,
) -> pd.DataFrame:
    """
    使用 pandas.get_dummies 对类别特征做 One-Hot 编码。
    如果 cat_cols 为 None，就自动选择 object 和 category 类型的列。
    """
    if cat_cols is None:
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    if len(cat_cols) == 0:
        return df.copy()

    df_cat = df[cat_cols]
    df_non_cat = df.drop(columns=cat_cols)

    df_cat_dummies = pd.get_dummies(df_cat, drop_first=drop_first)
    df_out = pd.concat([df_non_cat, df_cat_dummies], axis=1)

    return df_out


def df_standardize_numeric(
    df: pd.DataFrame,
    cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    对数值列做 z-score 标准化: (x - mean) / std
    返回:
        df_out, means, stds
    方便你在 val/test 上用同样的 mean/std 做变换。
    """
    df_out = df.copy()

    if cols is None:
        cols = df_out.select_dtypes(include=[np.number]).columns.tolist()

    means = df_out[cols].mean()
    stds = df_out[cols].std(ddof=0)
    stds_replaced = stds.replace(0.0, 1.0)

    df_out[cols] = (df_out[cols] - means) / stds_replaced

    return df_out, means, stds_replaced


def df_minmax_scale_numeric(
    df: pd.DataFrame,
    cols: Optional[List[str]] = None,
    feature_range=(0.0, 1.0),
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    对数值列做 Min-Max 归一化: (x - min) / (max - min) 映射到 feature_range。
    返回:
        df_out, mins, maxs
    """
    df_out = df.copy()

    if cols is None:
        cols = df_out.select_dtypes(include=[np.number]).columns.tolist()

    mins = df_out[cols].min()
    maxs = df_out[cols].max()

    # 避免除 0
    denom = (maxs - mins).replace(0.0, 1.0)
    scaled = (df_out[cols] - mins) / denom

    a, b = feature_range
    scaled = a + (b - a) * scaled

    df_out[cols] = scaled

    return df_out, mins, maxs
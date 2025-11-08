from typing import Optional

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator
import numpy as np


def build_classification_pipeline(
    model: BaseEstimator,
    num_cols: Optional[list] = None,
    cat_cols: Optional[list] = None,
    use_standard: bool = True,
    use_onehot: bool = False,
):
    """
    构建一个简单的分类 Pipeline：
    [ColumnTransformer(num_preprocess, cat_preprocess)] -> model

    num_cols / cat_cols:
        列索引列表（针对 numpy 2D），或列名列表（针对 pandas DataFrame）。
        如果为 None，表示不用这个部分。
    """
    transformers = []

    if use_standard and num_cols is not None:
        num_transformer = Pipeline(steps=[
            ("scaler", StandardScaler())
        ])
        transformers.append(("num", num_transformer, num_cols))

    if use_onehot and cat_cols is not None:
        cat_transformer = Pipeline(steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("cat", cat_transformer, cat_cols))

    if len(transformers) > 0:
        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="passthrough",  # 其他列保持原样
        )
        clf = Pipeline(steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ])
        return clf
    else:
        # 无预处理，直接模型
        return model


def build_regression_pipeline(
    model: BaseEstimator,
    num_cols: Optional[list] = None,
    use_standard: bool = True,
):
    """
    回归版（一般只对数值列做标准化）。
    """
    if use_standard and num_cols is not None:
        num_transformer = Pipeline(steps=[
            ("scaler", StandardScaler())
        ])
        preprocessor = ColumnTransformer(
            transformers=[("num", num_transformer, num_cols)],
            remainder="passthrough",
        )
        reg = Pipeline(steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ])
        return reg
    else:
        return model
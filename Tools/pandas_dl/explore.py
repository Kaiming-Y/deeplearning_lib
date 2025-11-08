from typing import Optional

import numpy as np
import pandas as pd


def df_basic_info(
    df: pd.DataFrame,
    show_head: bool = True,
    head_n: int = 5,
    describe: bool = True,
) -> None:
    """
    快速打印 DataFrame 的基本信息。
    - shape
    - dtypes
    - 前几行
    - describe()
    """
    print("=== DataFrame Shape ===")
    print(df.shape)
    print("\n=== Dtypes ===")
    print(df.dtypes)

    if show_head:
        print(f"\n=== Head (first {head_n} rows) ===")
        print(df.head(head_n))

    if describe:
        print("\n=== Describe (numeric columns) ===")
        print(df.describe())


def df_missing_report(df: pd.DataFrame, sort: bool = True) -> pd.DataFrame:
    """
    统计每列缺失值数量和比例。
    返回一个 DataFrame: columns = ['missing_count', 'missing_ratio']
    """
    total = len(df)
    missing_count = df.isna().sum()
    missing_ratio = missing_count / float(total)

    report = pd.DataFrame({
        "missing_count": missing_count,
        "missing_ratio": missing_ratio,
    })

    if sort:
        report = report.sort_values(by="missing_count", ascending=False)

    print("=== Missing Value Report ===")
    print(report)

    return report


def df_target_distribution(
    df: pd.DataFrame,
    target_col: str,
    normalize: bool = True,
) -> pd.Series:
    """
    打印并返回目标列的分布（频数和占比）。
    对于分类任务很有用。
    """
    counts = df[target_col].value_counts()
    ratios = df[target_col].value_counts(normalize=True)

    print(f"=== Target distribution for column '{target_col}' ===")
    print("Counts:")
    print(counts)
    print("\nRatios:")
    print(ratios)

    return ratios if normalize else counts
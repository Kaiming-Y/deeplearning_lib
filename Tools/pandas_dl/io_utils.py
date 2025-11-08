from typing import Any
import pandas as pd


def load_csv(path: str, **read_csv_kwargs) -> pd.DataFrame:
    """
    使用 pandas.read_csv 读取 CSV，返回 DataFrame。
    read_csv_kwargs 直接传给 pandas.read_csv。
    """
    df = pd.read_csv(path, **read_csv_kwargs)
    return df


def load_excel(path: str, sheet_name: Any = 0, **read_excel_kwargs) -> pd.DataFrame:
    """
    使用 pandas.read_excel 读取 Excel。
    sheet_name: 可以是 sheet 名或者 index（默认第一个）。
    """
    df = pd.read_excel(path, sheet_name=sheet_name, **read_excel_kwargs)
    return df


def save_df_csv(df: pd.DataFrame, path: str, index: bool = False, **to_csv_kwargs) -> None:
    """
    将 DataFrame 保存为 CSV。
    """
    df.to_csv(path, index=index, **to_csv_kwargs)
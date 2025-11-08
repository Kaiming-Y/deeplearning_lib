from typing import Optional, Tuple

import numpy as np
from scipy import sparse


def sparse_from_coo(
    rows: np.ndarray,
    cols: np.ndarray,
    data: np.ndarray,
    shape: Optional[Tuple[int, int]] = None,
    dtype=None,
) -> sparse.coo_matrix:
    """
    根据 COO 三元组构建稀疏矩阵。

    rows, cols, data: 一维向量，长度相同
    shape: (n_rows, n_cols)，若 None 则自动根据 rows/cols 最大值 + 1 推断
    """
    rows = np.asarray(rows, dtype=int)
    cols = np.asarray(cols, dtype=int)
    data = np.asarray(data, dtype=dtype if dtype is not None else float)

    if shape is None:
        n_rows = rows.max() + 1 if rows.size > 0 else 0
        n_cols = cols.max() + 1 if cols.size > 0 else 0
        shape = (n_rows, n_cols)

    mat = sparse.coo_matrix((data, (rows, cols)), shape=shape)
    return mat


def sparse_to_csr(mat: sparse.spmatrix) -> sparse.csr_matrix:
    """
    转为 CSR 格式，便于高效 matvec。
    """
    return mat.tocsr()


def sparse_matvec(
    mat: sparse.spmatrix,
    x: np.ndarray,
) -> np.ndarray:
    """
    稀疏矩阵 * 稠密向量/矩阵。

    mat: (M, N) 稀疏矩阵（coo/csr/...）
    x  : (N,) 或 (N, K)
    返回: (M,) 或 (M, K)
    """
    if not sparse.isspmatrix(mat):
        raise ValueError("mat 必须是 scipy.sparse 矩阵")

    x = np.asarray(x)
    y = mat @ x
    return np.asarray(y)


def normalize_sparse_rows(
    mat: sparse.spmatrix,
    eps: float = 1e-12,
) -> sparse.spmatrix:
    """
    对稀疏矩阵按行做 L1 归一化，使每一行元素和为 1（如果原来非零）。
    常用于 Bag-of-Words / TF-IDF 之类的概率归一化。

    返回归一化后的 CSR 矩阵。
    """
    csr = mat.tocsr().astype(float)
    row_sums = np.array(csr.sum(axis=1)).ravel()  # (M,)

    row_sums[row_sums == 0.0] = 1.0  # 避免除 0
    inv_row_sums = 1.0 / row_sums

    # csr.data 对应各非零元素，按行缩放
    # csr.indices / indptr 保持不变
    # 对每行 i，行内元素乘以 inv_row_sums[i]
    M = csr.shape[0]
    for i in range(M):
        start, end = csr.indptr[i], csr.indptr[i + 1]
        csr.data[start:end] *= inv_row_sums[i]

    return csr
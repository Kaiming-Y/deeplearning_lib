import numpy as np


def pad_sequences(seqs, pad_value=0, max_len=None, dtype=None):
    """
    seqs: list of 1D 序列（list/ndarray）
    返回: padded: (N, L), lengths: (N,)
    """
    if len(seqs) == 0:
        return np.array([]), np.array([])

    lengths = np.array([len(s) for s in seqs], dtype=int)
    if max_len is None:
        max_len = int(lengths.max())

    if dtype is None:
        dtype = np.array(seqs[0]).dtype

    N = len(seqs)
    padded = np.full((N, max_len), pad_value, dtype=dtype)
    for i, s in enumerate(seqs):
        L = min(len(s), max_len)
        padded[i, :L] = np.asarray(s, dtype=dtype)[:L]

    return padded, lengths


def make_padding_mask(lengths, max_len=None):
    """
    lengths: (N,) 每个序列的真实长度
    返回: mask: (N, L) bool，True 表示该位置是 padding（需要 mask）
    """
    lengths = np.asarray(lengths, dtype=int)
    if max_len is None:
        max_len = int(lengths.max())
    N = lengths.shape[0]
    idx = np.arange(max_len).reshape(1, -1)  # (1, L)
    mask = idx >= lengths.reshape(N, 1)      # (N, L)
    return mask


def make_causal_mask(L):
    """
    返回 (L, L) bool 类型的因果 mask:
    True 表示不允许访问（上三角），False 表示允许访问。
    可以用于 decoder self-attention。
    """
    idx = np.arange(L)
    # i < j 的上三角位置为 True（需要 mask）
    return idx.reshape(-1, 1) < idx.reshape(1, -1)
import numpy as np
from ..math_utils import softmax

def logits_to_probs(logits, temperature=1.0):
    """
    logits: (..., V)
    temperature: 温度 > 0
    """
    logits = np.asarray(logits)
    if temperature != 1.0:
        logits = logits / max(temperature, 1e-8)
    return softmax(logits, axis=-1)


def sample_categorical(probs, rng=None):
    """
    probs: (..., V)
    在最后一维上按概率采样，返回同 shape[:-1] 的 int 数组
    """
    if rng is None:
        rng = np.random

    probs = np.asarray(probs)
    shape = probs.shape[:-1]
    V = probs.shape[-1]
    flat = probs.reshape(-1, V)
    indices = []
    for p in flat:
        idx = rng.choice(V, p=p)
        indices.append(idx)
    return np.array(indices, dtype=int).reshape(shape)


def top_k_filter(logits, k):
    """
    logits: (..., V)
    保留 top-k，其余位置置为 -inf
    """
    logits = np.asarray(logits)
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    # 获取 top-k 阈值
    kth_vals = np.partition(logits, -k, axis=-1)[..., -k][..., None]
    mask = logits < kth_vals
    logits_filtered = logits.copy()
    logits_filtered[mask] = -1e9
    return logits_filtered


def top_p_filter(logits, p=0.9):
    """
    nucleus sampling: 保留累积概率 >= p 的最小集合
    logits: (..., V)
    """
    logits = np.asarray(logits)
    # 先转 prob
    probs = softmax(logits, axis=-1)
    # 降序排序
    sorted_indices = np.argsort(-probs, axis=-1)
    sorted_probs = np.take_along_axis(probs, sorted_indices, axis=-1)
    cum_probs = np.cumsum(sorted_probs, axis=-1)

    # 需要剔除的 mask（累积概率 > p 的那些）
    cutoff = cum_probs > p
    # 保证至少留一个
    cutoff[..., 0] = False

    probs_filtered = sorted_probs.copy()
    probs_filtered[cutoff] = 0.0
    # 归一化
    probs_filtered = probs_filtered / (probs_filtered.sum(axis=-1, keepdims=True) + 1e-12)

    # 放回原顺序
    probs_new = np.zeros_like(probs)
    np.put_along_axis(probs_new, sorted_indices, probs_filtered, axis=-1)
    # 再转回 logits（可选）
    logits_new = np.log(probs_new + 1e-12)
    return logits_new
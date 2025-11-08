import numpy as np
from ..linalg_utils import normalize_vectors

# ===== sinusoidal positional encoding =====

def sinusoidal_positional_encoding(max_len, d_model):
    """
    返回 (max_len, d_model)
    """
    position = np.arange(max_len)[:, np.newaxis]      # (max_len, 1)
    div_term = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
    pe = np.zeros((max_len, d_model), dtype=float)
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)
    return pe


def add_positional_encoding(x, pe):
    """
    x: (N, L, D)
    pe: (L, D)
    """
    return x + pe[np.newaxis, :, :]


# ===== attention mask =====

def causal_mask(seq_len):
    """
    下三角 mask: 允许看到自己和之前的 token
    返回 (1, 1, L, L) 推理时可直接广播
    """
    mask = np.tril(np.ones((seq_len, seq_len), dtype=float))
    return mask[np.newaxis, np.newaxis, :, :]


def padding_mask(pad_indices):
    """
    pad_indices: (N, L) 中 1 表示 padding, 0 表示非 padding
    返回 mask (N, 1, 1, L)，可用于注意力中加到 logits 上
    """
    pad_indices = np.asarray(pad_indices).astype(float)
    mask = (pad_indices == 0).astype(float)  # 1 for keep, 0 for pad
    return mask[:, np.newaxis, np.newaxis, :]


# ===== scaled dot-product attention =====

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Q, K, V: (N, H, L, D)
    mask:   (N, 1, L, L) or (1,1,L,L) 或 None
    返回: (N, H, L, D), 注意力权重 (N, H, L, L)
    """
    d_k = Q.shape[-1]
    scores = np.matmul(Q, np.swapaxes(K, -1, -2)) / np.sqrt(d_k)  # (N,H,L,L)

    if mask is not None:
        scores = scores + (mask - 1) * 1e9  # mask=1 keep, 0 -> -inf

    # softmax over last dim
    scores_max = np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores - scores_max)
    attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

    out = np.matmul(attn_weights, V)  # (N,H,L,D)
    return out, attn_weights


def multi_head_attention(x, W_q, W_k, W_v, W_o, num_heads, mask=None, dropout_p=0.0, rng=None):
    """
    numpy 版 multi-head self-attention（不写 Module，只是一个 op）
    x:   (N, L, d_model)
    W_q, W_k, W_v, W_o: (d_model, d_model)
    num_heads: H
    mask: (N, 1, L, L) 或 (1,1,L,L)，1 keep, 0 mask
    返回: (out, attn_weights)
    """
    if rng is None:
        rng = np.random

    N, L, d_model = x.shape
    H = num_heads
    d_head = d_model // H

    # 线性映射
    Q = x @ W_q   # (N,L,d_model)
    K = x @ W_k
    V = x @ W_v

    # (N,L,d_model) -> (N,H,L,d_head)
    def split_heads(t):
        return t.reshape(N, L, H, d_head).transpose(0, 2, 1, 3)

    Q = split_heads(Q)
    K = split_heads(K)
    V = split_heads(V)

    # scaled dot-product attention
    d_k = d_head
    scores = np.matmul(Q, np.swapaxes(K, -1, -2)) / np.sqrt(d_k)   # (N,H,L,L)

    if mask is not None:
        scores = scores + (mask - 1) * 1e9  # mask=1 keep, 0 -> -inf

    scores_max = np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores - scores_max)
    attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

    # dropout on attention weights（如果需要）
    if dropout_p > 0:
        drop_mask = (rng.rand(*attn_weights.shape) > dropout_p).astype(float)
        attn_weights = attn_weights * drop_mask / (1.0 - dropout_p + 1e-12)

    context = np.matmul(attn_weights, V)  # (N,H,L,d_head)

    # 合并 heads: (N,H,L,d_head) -> (N,L,d_model)
    context = context.transpose(0, 2, 1, 3).reshape(N, L, d_model)

    out = context @ W_o  # (N,L,d_model)
    return out, attn_weights
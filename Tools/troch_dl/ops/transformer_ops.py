import torch
import math

# ===== sinusoidal positional encoding =====

def sinusoidal_positional_encoding(max_len, d_model, device=None):
    """
    返回 (max_len, d_model) Tensor
    """
    if device is None:
        device = torch.device("cpu")
    position = torch.arange(0, max_len, dtype=torch.float, device=device).unsqueeze(1)  # (L,1)
    div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float, device=device)
                         * (-math.log(10000.0) / d_model))
    pe = torch.zeros(max_len, d_model, device=device)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe  # (L, d_model)

def add_positional_encoding(x, pe):
    """
    x:  (N, L, d_model)
    pe: (L, d_model)
    """
    return x + pe.unsqueeze(0)

# ===== mask 工具 =====

def causal_mask(seq_len, device=None):
    """
    下三角 mask: (1, 1, L, L)，1 表示可见，0 表示 mask
    """
    if device is None:
        device = torch.device("cpu")
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return mask.view(1, 1, seq_len, seq_len)


def padding_mask(pad_indices, device=None):
    """
    pad_indices: (N, L) 0 表示 pad, 非 0 表示 token
    返回: (N, 1, 1, L) mask，1 表示 keep, 0 表示 mask
    """
    if device is None:
        device = pad_indices.device
    # 假设 pad=0
    mask = (pad_indices != 0).float()
    return mask.view(mask.size(0), 1, 1, mask.size(1))


# ===== scaled dot-product attention =====

def scaled_dot_product_attention(Q, K, V, mask=None, dropout_p=0.0, training=True):
    """
    Q, K, V: (N, H, L, D)
    mask:    (N, 1, L, L) or (1,1,L,L) with 1 for keep, 0 for mask
    返回: (context, attn_weights)
    """
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)  # (N,H,L,L)

    if mask is not None:
        # 将被 mask 的位置减去一个大值
        scores = scores.masked_fill(mask == 0, float('-1e9'))

    attn_weights = torch.softmax(scores, dim=-1)
    if dropout_p > 0 and training:
        attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout_p)

    context = torch.matmul(attn_weights, V)  # (N,H,L,D)
    return context, attn_weights


# ===== multi-head attention 的 functional 写法（不定义 Module） =====

def multi_head_attention(x, W_q, W_k, W_v, W_o, num_heads, mask=None, dropout_p=0.0, training=True):
    """
    x: (N, L, d_model)
    W_q, W_k, W_v: (d_model, d_model)
    W_o: (d_model, d_model)
    num_heads: H
    """
    N, L, d_model = x.shape
    H = num_heads
    d_head = d_model // H

    # 线性变换
    Q = x @ W_q   # (N,L,d_model)
    K = x @ W_k
    V = x @ W_v

    # 分头: (N,L,H,d_head) -> (N,H,L,d_head)
    def split_heads(t):
        return t.view(N, L, H, d_head).transpose(1, 2)

    Q = split_heads(Q)
    K = split_heads(K)
    V = split_heads(V)

    context, attn_weights = scaled_dot_product_attention(
        Q, K, V, mask=mask, dropout_p=dropout_p, training=training
    )

    # 合并 heads: (N,H,L,d_head) -> (N,L,d_model)
    context = context.transpose(1, 2).contiguous().view(N, L, d_model)

    # 输出线性
    out = context @ W_o  # (N,L,d_model)
    return out, attn_weights
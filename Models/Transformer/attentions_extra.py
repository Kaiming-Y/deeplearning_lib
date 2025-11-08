# attentions_extra.py
import torch
from torch import nn
import torch.nn.functional as F


# ============================================================
# 通用工具：mask + softmax
# ============================================================
def masked_softmax(scores, mask=None, dim=-1):
    """
    scores: (..., L)
    mask:   同 shape，或可广播；1/True = 保留，0/False = mask 掉
    """
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    return F.softmax(scores, dim=dim)


# ============================================================
# 1. Luong Dot Attention: score(h_t, h_s) = h_t^T h_s
# ============================================================
class LuongDotAttention(nn.Module):
    """
    Luong dot attention:

      score(h_t, h_s) = h_t^T h_s
      α_t = softmax(score_t)
      context_t = Σ_s α_t,s * h_s

    用法:
      dec_hidden:  (B, H)
      enc_outputs:(B, T, H)
      mask:       (B, T) or None  (1=valid, 0=pad)
    """

    def __init__(self):
        super().__init__()

    def forward(self, dec_hidden, enc_outputs, mask=None):
        B, T, H = enc_outputs.shape
        # (B,1,H) * (B,T,H) -> sum over H -> (B,T)
        scores = torch.bmm(enc_outputs, dec_hidden.unsqueeze(2)).squeeze(2)  # (B,T)
        attn = masked_softmax(scores, mask, dim=-1)                          # (B,T)
        context = torch.bmm(attn.unsqueeze(1), enc_outputs).squeeze(1)      # (B,H)
        return context, attn


# ============================================================
# 2. Luong General Attention: score(h_t, h_s) = h_t^T W_a h_s
# ============================================================
class LuongGeneralAttention(nn.Module):
    """
    Luong general attention:

      score(h_t, h_s) = h_t^T W_a h_s

    实现方式：
      先对 encoder hidden 做线性变换: h'_s = W_a h_s
      再用 dot: score = h_t^T h'_s
    """

    def __init__(self, hidden_size):
        super().__init__()
        # W_a: (H,H)
        self.Wa = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, dec_hidden, enc_outputs, mask=None):
        """
        dec_hidden:  (B,H)
        enc_outputs:(B,T,H)
        """
        # enc_proj: (B,T,H)
        enc_proj = self.Wa(enc_outputs)
        # scores[n,t] = dot(dec_hidden[n], enc_proj[n,t])
        scores = torch.bmm(enc_proj, dec_hidden.unsqueeze(2)).squeeze(2)  # (B,T)
        attn = masked_softmax(scores, mask, dim=-1)                       # (B,T)
        context = torch.bmm(attn.unsqueeze(1), enc_outputs).squeeze(1)    # (B,H)
        return context, attn


# ============================================================
# 3. Luong Concat Attention: score = v_a^T tanh(W_a [h_t; h_s])
# ============================================================
class LuongConcatAttention(nn.Module):
    """
    Luong concat attention:

      score(h_t, h_s) = v_a^T tanh( W_a [h_t ; h_s] )

    其中:
      [h_t ; h_s] ∈ R^{2H}
      W_a ∈ R^{d_att x 2H}
      v_a ∈ R^{d_att}
    """

    def __init__(self, hidden_size, attn_dim=None):
        super().__init__()
        if attn_dim is None:
            attn_dim = hidden_size
        self.Wa = nn.Linear(hidden_size * 2, attn_dim, bias=True)
        self.va = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, dec_hidden, enc_outputs, mask=None):
        """
        dec_hidden:  (B,H)
        enc_outputs:(B,T,H)
        """
        B, T, H = enc_outputs.shape
        # 扩展 dec_hidden -> (B,T,H) 方便拼接
        dec_expanded = dec_hidden.unsqueeze(1).expand(-1, T, -1)   # (B,T,H)
        concat = torch.cat([dec_expanded, enc_outputs], dim=-1)    # (B,T,2H)

        e = torch.tanh(self.Wa(concat))      # (B,T,attn_dim)
        scores = self.va(e).squeeze(-1)      # (B,T)
        attn = masked_softmax(scores, mask, dim=-1)    # (B,T)
        context = torch.bmm(attn.unsqueeze(1), enc_outputs).squeeze(1)  # (B,H)
        return context, attn


# ============================================================
# 4. Bahdanau / Additive Attention:
#    score(h_t, h_s) = v_a^T tanh(W_1 h_t + W_2 h_s)
# ============================================================
class BahdanauAttention(nn.Module):
    """
    Bahdanau (Additive) Attention:

      score(h_t, h_s) = v_a^T tanh(W_1 h_t + W_2 h_s)

    与 Luong 的区别：
      - Luong: 先设计各种 score(h_t, h_s)，再 softmax
      - Bahdanau: 用 "additive" 形式 (W_1 h_t + W_2 h_s) 再过 tanh + v_a
    """

    def __init__(self, hidden_size, attn_dim=None):
        super().__init__()
        if attn_dim is None:
            attn_dim = hidden_size
        # W_1, W_2: H -> d_att
        self.W1 = nn.Linear(hidden_size, attn_dim, bias=False)
        self.W2 = nn.Linear(hidden_size, attn_dim, bias=False)
        # v_a: d_att -> 1
        self.va = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, dec_hidden, enc_outputs, mask=None):
        """
        dec_hidden:  (B,H)
        enc_outputs:(B,T,H)
        mask:       (B,T)  (1=valid, 0=pad)
        """
        B, T, H = enc_outputs.shape

        # (B,H) -> (B,1,d_att) -> (B,T,d_att)
        w1_ht = self.W1(dec_hidden).unsqueeze(1)            # (B,1,d_att)
        w1_ht = w1_ht.expand(-1, T, -1)                     # (B,T,d_att)

        # (B,T,H) -> (B,T,d_att)
        w2_hs = self.W2(enc_outputs)                        # (B,T,d_att)

        # e_t,s = v_a^T tanh(W_1 h_t + W_2 h_s)
        e = torch.tanh(w1_ht + w2_hs)                       # (B,T,d_att)
        scores = self.va(e).squeeze(-1)                     # (B,T)

        attn = masked_softmax(scores, mask, dim=-1)         # (B,T)
        context = torch.bmm(attn.unsqueeze(1), enc_outputs).squeeze(1)  # (B,H)
        return context, attn
    

# ============================================================
# 5. Rotary Positional Embedding (RoPE)
# ============================================================
class RotaryEmbedding(nn.Module):
    """
    Rotary Positional Embedding (RoPE) 简化实现：

      假设要对 Q, K 的最后一维 d_head 施加旋转，
      位置 pos = 0..L-1，对偶数/奇数维成对使用 (cos, sin) 旋转。

    常用在多头注意力中：
      Q_rot = rope(Q, cos, sin)
      K_rot = rope(K, cos, sin)
    """

    def __init__(self, dim, base=10000.0, max_len=2048):
        """
        dim:  每个 head 的维度 d_head（必须为偶数）
        base: 频率基数，和 sinusoidal PE 类似
        """
        super().__init__()
        assert dim % 2 == 0, "RoPE dim 必须是偶数"

        self.dim = dim
        self.base = base
        self.max_len = max_len

        # 预计算频率： (dim/2,)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)  # (dim/2,)

    def get_sin_cos(self, seq_len, device=None):
        """
        返回:
          cos: (1, 1, L, dim)
          sin: (1, 1, L, dim)
        """
        if device is None:
            device = self.inv_freq.device
        positions = torch.arange(seq_len, device=device).float()  # (L,)
        freqs = torch.einsum("l,d->ld", positions, self.inv_freq)  # (L, dim/2)

        # 展开成 (L, dim)
        cos = torch.zeros(seq_len, self.dim, device=device)
        sin = torch.zeros(seq_len, self.dim, device=device)
        cos[:, 0::2] = torch.cos(freqs)
        cos[:, 1::2] = torch.cos(freqs)
        sin[:, 0::2] = torch.sin(freqs)
        sin[:, 1::2] = torch.sin(freqs)

        cos = cos.unsqueeze(0).unsqueeze(0)  # (1,1,L,dim)
        sin = sin.unsqueeze(0).unsqueeze(0)  # (1,1,L,dim)
        return cos, sin

    def rotate_half(self, x):
        """
        x: (..., dim)
        把最后一维拆成 (even, odd)，做 2D 旋转： (x1, x2) -> (-x2, x1)
        """
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        # return (-x2, x1) interleaved
        x_rotated = torch.stack([-x2, x1], dim=-1)  # (..., dim/2, 2)
        return x_rotated.reshape(x.shape)

    def apply_rotary(self, x, cos, sin):
        """
        x:   (B, n_heads, L, dim)
        cos: (1, 1, L, dim)
        sin: (1, 1, L, dim)
        """
        return x * cos + self.rotate_half(x) * sin

    def forward(self, x):
        """
        用法 1（简单模式）：
          x: (B, n_heads, L, dim)
          在内部根据 L 生成 cos/sin 并直接返回 x_rot。
        """
        B, n_heads, L, dim = x.shape
        assert dim == self.dim
        cos, sin = self.get_sin_cos(L, device=x.device)
        return self.apply_rotary(x, cos, sin)
import math
import torch
from torch import nn
import torch.nn.functional as F


# ============================================================
# 1. Scaled Dot-Product Attention
# ============================================================
class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention:

      scores = Q K^T / sqrt(d_k)
      attn   = softmax(scores, dim=-1)
      out    = attn V

    其中 mask 一般是:
      - 1: 保留（可见）
      - 0: 屏蔽（不可见）
    """

    def __init__(self):
        super().__init__()

    def forward(self, Q, K, V, mask=None):
        """
        Q: (B, h, L_q, d_k)
        K: (B, h, L_k, d_k)
        V: (B, h, L_k, d_v)
        mask: (B, 1, L_q, L_k) 或可广播到 scores 的形状

        return:
          out: (B, h, L_q, d_v)
          attn: (B, h, L_q, L_k)
        """
        d_k = Q.size(-1)
        scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)  # (B,h,L_q,L_k)

        if mask is not None:
            # mask == 0 的地方设成 -inf
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        out = attn @ V
        return out, attn


# ============================================================
# 2. Multi-Head Attention
# ============================================================
class MultiHeadAttention(nn.Module):
    """
    多头注意力（可用于自注意力和一般 Q-K-V 注意力）：

      输入:
        query: (B, L_q, d_model)
        key  : (B, L_k, d_model)
        value: (B, L_k, d_model)

      步骤:
        1. 线性变换得到 Q, K, V
        2. 分成 h 个头
        3. 对每个头做 Scaled Dot-Product Attention
        4. 拼回 (B, L_q, d_model) 并线性映射
    """

    def __init__(self, d_model, num_heads, dropout=0.1, use_rope: bool = False, rope_max_len: int = 2048):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads

        # 线性层: 投影到多头 Q,K,V 空间
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        # 输出线性层
        self.W_o = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention()
        self.dropout = nn.Dropout(dropout)
        
        # === RoPE 相关 ===
        self.use_rope = use_rope
        if use_rope:
            # 对单个 head 维度 d_k 做旋转
            self.rotary = RotaryEmbedding(dim=self.d_k, max_len=rope_max_len)
        else:
            self.rotary = None

    def _split_heads(self, x):
        """
        x: (B, L, d_model)
        return: (B, h, L, d_k)
        """
        B, L, _ = x.shape
        x = x.view(B, L, self.num_heads, self.d_k)  # (B,L,h,d_k)
        return x.permute(0, 2, 1, 3)                # (B,h,L,d_k)

    def _combine_heads(self, x):
        """
        x: (B, h, L, d_k)
        return: (B, L, d_model)
        """
        B, h, L, d_k = x.shape
        x = x.permute(0, 2, 1, 3).contiguous()      # (B,L,h,d_k)
        return x.view(B, L, h * d_k)                # (B,L,d_model)

    def forward(self, query, key, value, mask=None):
        """
        query: (B, L_q, d_model)
        key  : (B, L_k, d_model)
        value: (B, L_k, d_model)
        mask : (B, 1, L_q, L_k) 或可广播

        return:
          out: (B, L_q, d_model)
          attn: (B, h, L_q, L_k)
        """
        B, L_q, _ = query.shape
        B, L_k, _ = key.shape

        Q = self.W_q(query)  # (B,L_q,d_model)
        K = self.W_k(key)    # (B,L_k,d_model)
        V = self.W_v(value)  # (B,L_k,d_model)

        Q = self._split_heads(Q)  # (B,h,L_q,d_k)
        K = self._split_heads(K)  # (B,h,L_k,d_k)
        V = self._split_heads(V)  # (B,h,L_k,d_v)
        
        # === 在这里应用 RoPE 到 Q / K ===
        if self.rotary is not None:
            # 分别根据 L_q / L_k 生成对应长度的位置 cos/sin
            cos_q, sin_q = self.rotary.get_sin_cos(L_q, device=Q.device)   # (1,1,L_q,d_k)
            cos_k, sin_k = self.rotary.get_sin_cos(L_k, device=K.device)   # (1,1,L_k,d_k)
            Q = self.rotary.apply_rotary(Q, cos_q, sin_q)  # (B,h,L_q,d_k)
            K = self.rotary.apply_rotary(K, cos_k, sin_k)  # (B,h,L_k,d_k)

        if mask is not None:
            # mask: (B,1,L_q,L_k) -> (B,h,L_q,L_k)
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)  # (B,1,L_q,L_k)
            mask = mask.expand(-1, self.num_heads, -1, -1)

        out, attn = self.attention(Q, K, V, mask)  # out: (B,h,L_q,d_v)
        out = self._combine_heads(out)             # (B,L_q,d_model)
        out = self.W_o(out)                        # (B,L_q,d_model)
        out = self.dropout(out)
        return out, attn


# ============================================================
# 3. Positional Encoding (正弦位置编码)
# ============================================================
class PositionalEncoding(nn.Module):
    """
    正弦位置编码 (Sinusoidal PE)

      pe[pos, 2i]   = sin(pos / 10000^(2i/d_model))
      pe[pos, 2i+1] = cos(pos / 10000^(2i/d_model))

    用法:
      x: (B, L, d_model)
      out = x + pe[:L]
    """

    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)           # (L, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)  # (L, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )  # (d_model/2,)

        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维
        pe = pe.unsqueeze(0)  # (1, L, d_model)

        # 注册为 buffer，作为常数用
        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        x: (B, L, d_model)
        """
        L = x.size(1)
        x = x + self.pe[:, :L, :]
        return self.dropout(x)

class RotaryEmbedding(nn.Module):
    """
    Rotary Positional Embedding (RoPE) 简化实现：

      假设要对 Q, K 的最后一维 d_head 施加旋转，
      位置 pos = 0..L-1，对偶数/奇数维成对使用 (cos, sin) 旋转。

    常用在多头注意力中：
      Q_rot = rope.apply_rotary(Q, cos, sin)
      K_rot = rope.apply_rotary(K, cos, sin)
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

        # 预计算频率: (dim/2,)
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
        把最后一维拆成 (even, odd)，做 2D 旋转: (x1, x2) -> (-x2, x1)
        """
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        x_rot = torch.stack([-x2, x1], dim=-1)  # (...,dim/2,2)
        return x_rot.reshape(x.shape)

    def apply_rotary(self, x, cos, sin):
        """
        x:   (B, n_heads, L, dim)
        cos: (1, 1, L, dim)
        sin: (1, 1, L, dim)
        """
        return x * cos + self.rotate_half(x) * sin

# ============================================================
# 4. Position-wise Feed-Forward Network
# ============================================================
class PositionwiseFeedForward(nn.Module):
    """
    前馈网络 (FFN):

      FFN(x) = max(0, x W1 + b1) W2 + b2
      逐位置独立地对每个 token 做两层 MLP
    """

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x: (B, L, d_model)
        """
        out = self.fc1(x)
        out = F.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.dropout(out)
        return out


# ============================================================
# 5. Transformer Encoder Block
# ============================================================
class TransformerEncoderBlock(nn.Module):
    """
    Transformer Encoder Block:

      x -> LN -> MHA -> +x -> LN -> FFN -> + (x+MHA) -> out
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        # self.self_attn = MultiHeadAttention(
        #     d_model, num_heads, dropout, use_rope=True
        # )
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        """
        x: (B, L, d_model)
        src_mask: (B, 1, 1, L) 或 (B,1,L,L) 可广播
        """
        # self-attention + 残差 + LN
        x_norm = self.norm1(x)
        attn_out, attn = self.self_attn(x_norm, x_norm, x_norm, src_mask)
        x = x + self.dropout(attn_out)

        # FFN + 残差 + LN
        x_norm = self.norm2(x)
        ffn_out = self.ffn(x_norm)
        x = x + self.dropout(ffn_out)

        return x, attn


# ============================================================
# 6. Transformer Encoder (多层堆叠)
# ============================================================
class TransformerEncoder(nn.Module):
    """
    多层 Encoder Block 堆叠：

      input_ids -> embedding -> pos_encoding -> N 层 encoder_block
    """

    def __init__(
        self,
        vocab_size,
        d_model=512,
        num_layers=6,
        num_heads=8,
        d_ff=2048,
        max_len=512,
        dropout=0.1,
        padding_idx=0,
    ):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        self.layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        self.padding_idx = padding_idx

    def make_src_mask(self, src_ids):
        """
        src_ids: (B, L)
        返回 mask: (B, 1, 1, L)
          1 代表可见，0 代表 padding（被 mask）
        """
        mask = (src_ids != self.padding_idx).unsqueeze(1).unsqueeze(2)  # (B,1,1,L)
        return mask  # bool 或 0/1 都行，后面 masked_fill ==0

    def forward(self, src_ids):
        """
        src_ids: (B, L) 词 ID
        return:
          memory: (B, L, d_model)
        """
        src_mask = self.make_src_mask(src_ids)  # (B,1,1,L)

        x = self.embedding(src_ids) * math.sqrt(self.d_model)  # (B,L,d_model)
        x = self.pos_encoding(x)

        attn_weights = []
        for layer in self.layers:
            x, attn = layer(x, src_mask)
            attn_weights.append(attn)

        x = self.norm(x)
        return x, src_mask, attn_weights


# ============================================================
# 7. Transformer Decoder Block
# ============================================================
class TransformerDecoderBlock(nn.Module):
    """
    Transformer Decoder Block：

      1. masked self-attention (防止看见未来)
      2. encoder-decoder cross-attention
      3. FFN

      每一步都有残差 + layernorm
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        # self.self_attn = MultiHeadAttention(
        #     d_model, num_heads, dropout, use_rope=True
        # )
        # self.cross_attn = MultiHeadAttention(
        #     d_model, num_heads, dropout, use_rope=False
        # )
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)  # for self-attn
        self.norm2 = nn.LayerNorm(d_model)  # for cross-attn
        self.norm3 = nn.LayerNorm(d_model)  # for ffn

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
        """
        x: (B, L_tgt, d_model)   当前 decoder 输入
        memory: (B, L_src, d_model) encoder 输出
        tgt_mask:    (B,1,L_tgt,L_tgt)  包含 padding + causal mask
        memory_mask: (B,1,L_tgt,L_src)  padding mask
        """
        # 1) masked self-attention
        x_norm = self.norm1(x)
        self_attn_out, self_attn = self.self_attn(
            x_norm, x_norm, x_norm, tgt_mask
        )
        x = x + self.dropout(self_attn_out)

        # 2) encoder-decoder attention
        x_norm = self.norm2(x)
        cross_attn_out, cross_attn = self.cross_attn(
            x_norm, memory, memory, memory_mask
        )
        x = x + self.dropout(cross_attn_out)

        # 3) FFN
        x_norm = self.norm3(x)
        ffn_out = self.ffn(x_norm)
        x = x + self.dropout(ffn_out)

        return x, self_attn, cross_attn


# ============================================================
# 8. Transformer Decoder
# ============================================================
class TransformerDecoder(nn.Module):
    """
    多层 Decoder Block 堆叠：

      tgt_ids -> embedding -> pos_encoding -> N 层 decoder_block
    """

    def __init__(
        self,
        vocab_size,
        d_model=512,
        num_layers=6,
        num_heads=8,
        d_ff=2048,
        max_len=512,
        dropout=0.1,
        padding_idx=0,
    ):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        self.layers = nn.ModuleList([
            TransformerDecoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        self.padding_idx = padding_idx

    def make_tgt_mask(self, tgt_ids):
        """
        生成 decoder 的 mask:
          - padding mask
          - 后续 mask (防止看到未来 token)

        tgt_ids: (B, L_tgt)
        return: mask: (B, 1, L_tgt, L_tgt)
        """
        B, L = tgt_ids.shape
        # padding mask
        pad_mask = (tgt_ids != self.padding_idx).unsqueeze(1).unsqueeze(2)  # (B,1,1,L)

        # subsequent mask: 上三角为 1 的 mask（未来位置 = 0）
        # (L, L)，下三角含对角线为 1
        subsequent_mask = torch.tril(torch.ones(L, L, device=tgt_ids.device)).bool()
        subsequent_mask = subsequent_mask.unsqueeze(0).unsqueeze(1)  # (1,1,L,L)

        # 组合: 两者都为 True 才可见
        mask = pad_mask & subsequent_mask  # (B,1,L,L)
        return mask  # bool

    def make_memory_mask(self, tgt_ids, src_mask):
        """
        memory_mask: 用于 cross-attention
          - src_mask: (B,1,1,L_src)
          - tgt 长度为 L_tgt，需要 broadcast 成 (B,1,L_tgt,L_src)
        """
        # src_mask: (B,1,1,L_src) -> (B,1,L_tgt,L_src)
        B, L_tgt = tgt_ids.shape
        Bm, one1, one2, L_src = src_mask.shape
        assert B == Bm
        mem_mask = src_mask.expand(B, 1, L_tgt, L_src)
        return mem_mask

    def forward(self, tgt_ids, memory, src_mask):
        """
        tgt_ids: (B, L_tgt)
        memory:  (B, L_src, d_model)
        src_mask: (B,1,1,L_src)

        return:
          out: (B, L_tgt, d_model)
        """
        tgt_mask = self.make_tgt_mask(tgt_ids)        # (B,1,L_tgt,L_tgt)
        mem_mask = self.make_memory_mask(tgt_ids, src_mask)  # (B,1,L_tgt,L_src)

        x = self.embedding(tgt_ids) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)

        self_attn_weights = []
        cross_attn_weights = []

        for layer in self.layers:
            x, self_attn, cross_attn = layer(x, memory, tgt_mask, mem_mask)
            self_attn_weights.append(self_attn)
            cross_attn_weights.append(cross_attn)

        x = self.norm(x)
        return x, self_attn_weights, cross_attn_weights


# ============================================================
# 9. 示例模型 1: TransformerClassifier (文本分类)
# ============================================================
class TransformerClassifier(nn.Module):
    """
    简单文本分类模型:

      输入: token_ids (B, L)
      步骤:
        1. Encoder 得到 (B, L, d_model)
        2. 对所有位置做平均池化 / 取 CLS 位置
        3. 线性分类到 num_classes

    为了简单，使用 mean pooling。
    """

    def __init__(
        self,
        vocab_size,
        num_classes,
        d_model=256,
        num_layers=4,
        num_heads=4,
        d_ff=1024,
        max_len=256,
        dropout=0.1,
        padding_idx=0,
    ):
        super().__init__()
        self.encoder = TransformerEncoder(
            vocab_size=vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            max_len=max_len,
            dropout=dropout,
            padding_idx=padding_idx,
        )
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, input_ids):
        """
        input_ids: (B, L)
        return: logits: (B, num_classes)
        """
        memory, src_mask, _ = self.encoder(input_ids)   # memory: (B,L,d_model)
        # mean pooling (只考虑非 padding)
        mask = src_mask.squeeze(1).squeeze(1).float()   # (B,L)
        # 避免除 0：加一个很小的 eps
        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1e-6)  # (B,1)
        pooled = (memory * mask.unsqueeze(-1)).sum(dim=1) / lengths  # (B,d_model)
        logits = self.fc(pooled)
        return logits


# ============================================================
# 10. 示例模型 2: TransformerSeq2Seq (翻译/生成)
# ============================================================
class TransformerSeq2Seq(nn.Module):
    """
    标准 Encoder-Decoder Transformer (简化版)：

      src_ids: (B, L_src)
      tgt_ids: (B, L_tgt)

      训练时一般:
        - tgt_ids 的输入是 <bos> + y[:-1]
        - loss 对齐到 y（shifted target）
    """

    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=512,
        num_layers=6,
        num_heads=8,
        d_ff=2048,
        max_len=512,
        dropout=0.1,
        padding_idx=0,
    ):
        super().__init__()
        self.encoder = TransformerEncoder(
            vocab_size=src_vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            max_len=max_len,
            dropout=dropout,
            padding_idx=padding_idx,
        )
        self.decoder = TransformerDecoder(
            vocab_size=tgt_vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            max_len=max_len,
            dropout=dropout,
            padding_idx=padding_idx,
        )
        self.output_proj = nn.Linear(d_model, tgt_vocab_size)

    def forward(self, src_ids, tgt_ids):
        """
        src_ids: (B,L_src)
        tgt_ids: (B,L_tgt)  (已 shift 好的 decoder 输入)
        return: logits: (B,L_tgt,V_tgt)
        """
        memory, src_mask, _ = self.encoder(src_ids)                    # (B,L_src,d_model)
        dec_out, self_attn, cross_attn = self.decoder(
            tgt_ids, memory, src_mask
        )                                                              # (B,L_tgt,d_model)
        logits = self.output_proj(dec_out)                             # (B,L_tgt,V_tgt)
        return logits
    
    
def cross_entropy_logits(logits, targets):
    """
    logits: (B, C) 或 (B,T,C) / (T,B,C)
    targets: 同时间维的 int64 标签
    只做最后一维 softmax + CE。
    """
    if logits.dim() == 2:
        # (B,C)
        log_probs = logits - logits.logsumexp(dim=-1, keepdim=True)
        loss = -log_probs[torch.arange(logits.size(0)), targets].mean()
        return loss
    else:
        # 展平时间维
        # e.g. (B,T,C) & (B,T)
        num_classes = logits.size(-1)
        logits_flat = logits.reshape(-1, num_classes)
        targets_flat = targets.reshape(-1)
        log_probs = logits_flat - logits_flat.logsumexp(dim=-1, keepdim=True)
        loss = -log_probs[torch.arange(logits_flat.size(0)), targets_flat].mean()
        return loss

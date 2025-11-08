import numpy as np


# ============================================================
# 通用工具
# ============================================================
def softmax(x, axis=-1):
    x_max = np.max(x, axis=axis, keepdims=True)
    x_shift = x - x_max
    exp_x = np.exp(x_shift)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


# ============================================================
# 1. Scaled Dot-Product Attention (NP 版, 可带多头形状)
# ============================================================
class ScaledDotProductAttentionNP:
    """
    Scaled Dot-Product Attention:

      scores = Q K^T / sqrt(d_k)
      A      = softmax(scores, dim=-1)
      out    = A V

    这里实现的是“多头内部的注意力”：

      Q: (N, h, L_q, d_k)
      K: (N, h, L_k, d_k)
      V: (N, h, L_k, d_v)
      mask: (N, 1 或 h, L_q, L_k)，0=mask，1=可见

    返回:
      out:  (N, h, L_q, d_v)
      A:    (N, h, L_q, L_k)
    """

    def __init__(self):
        self.cache = None

    def forward(self, Q, K, V, mask=None):
        N, h, L_q, d_k = Q.shape
        _, _, L_k, d_v = V.shape

        scale = 1.0 / np.sqrt(d_k)
        scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) * scale  # (N,h,L_q,L_k)

        if mask is not None:
            # mask==0 的位置给一个大负数
            scores = np.where(mask == 0, -1e9, scores)

        A = softmax(scores, axis=-1)               # (N,h,L_q,L_k)
        out = np.matmul(A, V)                      # (N,h,L_q,d_v)

        self.cache = (Q, K, V, A, mask, scale)
        return out, A

    def backward(self, d_out):
        """
        d_out: (N,h,L_q,d_v)
        返回:
          dQ: (N,h,L_q,d_k)
          dK: (N,h,L_k,d_k)
          dV: (N,h,L_k,d_v)
        """
        Q, K, V, A, mask, scale = self.cache
        N, h, L_q, d_k = Q.shape
        _, _, L_k, d_v = V.shape

        # out = A V
        # dV = A^T d_out
        dV = np.matmul(A.transpose(0, 1, 3, 2), d_out)    # (N,h,L_k,d_v)
        dA = np.matmul(d_out, V.transpose(0, 1, 3, 2))    # (N,h,L_q,L_k)

        # softmax backward: A = softmax(scores)
        # dScores = A * (dA - sum(dA * A, axis=-1, keepdims=True))
        tmp = np.sum(dA * A, axis=-1, keepdims=True)      # (N,h,L_q,1)
        dScores = A * (dA - tmp)                          # (N,h,L_q,L_k)

        # scores = (Q K^T) * scale
        # dQ = dScores K * scale
        # dK = dScores^T Q * scale
        dQ = np.matmul(dScores, K) * scale                # (N,h,L_q,d_k)
        dK = np.matmul(dScores.transpose(0, 1, 3, 2), Q) * scale  # (N,h,L_k,d_k)

        # mask 对 scores 只是截断，不对 mask 求导，所以不管 mask 的梯度
        return dQ, dK, dV


# ============================================================
# 2. Multi-Head Attention (NP 版)
# ============================================================
class MultiHeadAttentionNP:
    """
    多头注意力（自注意力 / 一般 Q-K-V 注意力）np 版：

      输入:
        query: (N, L_q, D)
        key  : (N, L_k, D)
        value: (N, L_k, D)
      输出:
        out: (N, L_q, D)

      内部：
        - Q_lin = query W_q   -> (N,L_q,D)
        - K_lin = key   W_k   -> (N,L_k,D)
        - V_lin = value W_v   -> (N,L_k,D)
        - reshape 成 (N,h,L,dk)，做 ScaledDotProductAttention
        - concat heads, 线性映射 W_o
    """

    def __init__(self, model_dim, num_heads, weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)

        assert model_dim % num_heads == 0
        self.D = model_dim
        self.h = num_heads
        self.d_k = model_dim // num_heads
        self.d_v = model_dim // num_heads

        # 参数: (D,D)
        self.W_q = np.random.randn(self.D, self.D) * weight_scale
        self.W_k = np.random.randn(self.D, self.D) * weight_scale
        self.W_v = np.random.randn(self.D, self.D) * weight_scale
        self.W_o = np.random.randn(self.D, self.D) * weight_scale

        # 梯度
        self.dW_q = np.zeros_like(self.W_q)
        self.dW_k = np.zeros_like(self.W_k)
        self.dW_v = np.zeros_like(self.W_v)
        self.dW_o = np.zeros_like(self.W_o)

        self.attn = ScaledDotProductAttentionNP()
        self.cache = None

    def _split_heads(self, X_lin, L_q_or_k):
        """
        X_lin: (N, L, D)
        return: (N, h, L, d_k)
        """
        N, L, D = X_lin.shape
        x = X_lin.reshape(N, L, self.h, self.d_k)    # (N,L,h,d_k)
        x = x.transpose(0, 2, 1, 3)                 # (N,h,L,d_k)
        return x

    def _combine_heads(self, out_heads):
        """
        out_heads: (N,h,L_q,d_v)
        return: (N,L_q,D)
        """
        N, h, L_q, d_v = out_heads.shape
        x = out_heads.transpose(0, 2, 1, 3)  # (N,L_q,h,d_v)
        x = x.reshape(N, L_q, h * d_v)       # (N,L_q,D)
        return x

    def forward(self, query, key, value, mask=None):
        """
        query: (N,L_q,D)
        key  : (N,L_k,D)
        value: (N,L_k,D)
        mask : (N,1,L_q,L_k) 或 None
        """
        N, L_q, D = query.shape
        _, L_k, _ = key.shape
        assert D == self.D

        # 线性映射
        Q_lin = query @ self.W_q       # (N,L_q,D)
        K_lin = key   @ self.W_k       # (N,L_k,D)
        V_lin = value @ self.W_v       # (N,L_k,D)

        # 拆成多头
        Q = self._split_heads(Q_lin, L_q)  # (N,h,L_q,d_k)
        K = self._split_heads(K_lin, L_k)  # (N,h,L_k,d_k)
        V = self._split_heads(V_lin, L_k)  # (N,h,L_k,d_v)

        # mask 需要扩维到 (N,h,L_q,L_k)
        if mask is not None:
            if mask.ndim == 3:
                mask = mask[:, None, :, :]  # (N,1,L_q,L_k)
            if mask.shape[1] == 1 and self.h > 1:
                mask = np.repeat(mask, self.h, axis=1)  # (N,h,L_q,L_k)

        out_heads, A = self.attn.forward(Q, K, V, mask)  # (N,h,L_q,d_v)
        H = self._combine_heads(out_heads)               # (N,L_q,D)

        # 输出线性
        out = H @ self.W_o                               # (N,L_q,D)

        self.cache = (query, key, value,
                      Q_lin, K_lin, V_lin,
                      Q, K, V,
                      out_heads, H, mask)
        return out, A

    def backward(self, d_out):
        """
        d_out: (N,L_q,D)
        返回:
          d_query: (N,L_q,D)
          d_key:   (N,L_k,D)
          d_value: (N,L_k,D)
        """
        (query, key, value,
         Q_lin, K_lin, V_lin,
         Q, K, V,
         out_heads, H, mask) = self.cache
        N, L_q, D = query.shape
        _, L_k, _ = key.shape

        # out = H W_o
        H_flat = H.reshape(N * L_q, D)
        d_out_flat = d_out.reshape(N * L_q, D)
        self.dW_o = H_flat.T @ d_out_flat              # (D,D)
        dH = d_out @ self.W_o.T                        # (N,L_q,D)

        # H 由多头 concat 而来
        d_out_heads = dH.reshape(N, L_q, self.h, self.d_v)
        d_out_heads = d_out_heads.transpose(0, 2, 1, 3)  # (N,h,L_q,d_v)

        # 通过 scaled dot-product attention 反传
        dQ, dK, dV = self.attn.backward(d_out_heads)    # (N,h,L_q/d_k),(N,h,L_k,d_k)...

        # 多头拼回线性空间
        dQ_lin = dQ.transpose(0, 2, 1, 3).reshape(N, L_q, D)  # (N,L_q,D)
        dK_lin = dK.transpose(0, 2, 1, 3).reshape(N, L_k, D)  # (N,L_k,D)
        dV_lin = dV.transpose(0, 2, 1, 3).reshape(N, L_k, D)  # (N,L_k,D)

        # Q_lin = query W_q
        query_flat = query.reshape(N * L_q, D)
        dQ_lin_flat = dQ_lin.reshape(N * L_q, D)
        self.dW_q = query_flat.T @ dQ_lin_flat               # (D,D)
        d_query = dQ_lin @ self.W_q.T                        # (N,L_q,D)

        # K_lin = key W_k
        key_flat = key.reshape(N * L_k, D)
        dK_lin_flat = dK_lin.reshape(N * L_k, D)
        self.dW_k = key_flat.T @ dK_lin_flat
        d_key = dK_lin @ self.W_k.T

        # V_lin = value W_v
        value_flat = value.reshape(N * L_k, D)
        dV_lin_flat = dV_lin.reshape(N * L_k, D)
        self.dW_v = value_flat.T @ dV_lin_flat
        d_value = dV_lin @ self.W_v.T

        return d_query, d_key, d_value

    def params_and_grads(self):
        params = [self.W_q, self.W_k, self.W_v, self.W_o]
        grads  = [self.dW_q, self.dW_k, self.dW_v, self.dW_o]
        return params, grads


# ============================================================
# 3. LayerNorm (NP 版, 有 gamma/beta)
# ============================================================
class LayerNormNP:
    """
    对最后一维做 LayerNorm：
      y = (x - mean) / sqrt(var + eps) * gamma + beta

    x: (N,T,D)
    gamma, beta: (D,)
    """

    def __init__(self, D, eps=1e-5):
        self.D = D
        self.eps = eps

        self.gamma = np.ones(D, dtype=np.float32)
        self.beta = np.zeros(D, dtype=np.float32)

        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta = np.zeros_like(self.beta)

        self.cache = None

    def forward(self, x):
        """
        x: (N,T,D)
        """
        N, T, D = x.shape
        assert D == self.D

        x_2d = x.reshape(-1, D)                    # (N*T, D)
        mu = x_2d.mean(axis=1, keepdims=True)      # (N*T,1)
        var = x_2d.var(axis=1, keepdims=True)      # (N*T,1)
        std = np.sqrt(var + self.eps)
        x_hat = (x_2d - mu) / std                  # (N*T,D)

        y_2d = x_hat * self.gamma + self.beta      # broadcast (D,)
        y = y_2d.reshape(N, T, D)

        self.cache = (x_2d, x_hat, mu, var, std)
        return y

    def backward(self, dy):
        """
        dy: (N,T,D)
        return: dx: (N,T,D)
        """
        x_2d, x_hat, mu, var, std = self.cache
        N2, D = x_2d.shape

        dy_2d = dy.reshape(N2, D)

        # gamma, beta 梯度
        self.dgamma = np.sum(dy_2d * x_hat, axis=0)   # (D,)
        self.dbeta = np.sum(dy_2d, axis=0)           # (D,)

        d_x_hat = dy_2d * self.gamma                 # (N2,D)

        # 对每一行做 LN 的导数（标准公式）
        # 参考：dx = (1/N) * 1/std * [N*d_x_hat - sum(d_x_hat) - x_hat*sum(d_x_hat*x_hat)]
        N = D
        sum_dxh = np.sum(d_x_hat, axis=1, keepdims=True)               # (N2,1)
        sum_dxh_xhat = np.sum(d_x_hat * x_hat, axis=1, keepdims=True)  # (N2,1)

        dx = (d_x_hat * N - sum_dxh - x_hat * sum_dxh_xhat) / (N * std)  # (N2,D)

        dx = dx.reshape(-1, 1, D)  # 先 (N2,1,D)
        # 注意这里我们原来是 (N,T,D) 展平成 (N*T,D)，
        # 所以 reshape 回来时用原始 (N,T,D)
        # 用传进来的 dy 的形状作为参考
        N_batch, T, D_ = dy.shape
        dx = dx.reshape(N_batch, T, D_)
        return dx

    def params_and_grads(self):
        return [self.gamma, self.beta], [self.dgamma, self.dbeta]


# ============================================================
# 4. Position-wise Feed-Forward Network (NP 版)
# ============================================================
class PositionwiseFFNNP:
    """
    FFN(x) = ReLU(x W1 + b1) W2 + b2

    x: (N,T,D)
    """

    def __init__(self, model_dim, hidden_dim, weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)
        D = model_dim
        H = hidden_dim

        self.W1 = np.random.randn(D, H) * weight_scale
        self.b1 = np.zeros(H, dtype=np.float32)
        self.W2 = np.random.randn(H, D) * weight_scale
        self.b2 = np.zeros(D, dtype=np.float32)

        self.dW1 = np.zeros_like(self.W1)
        self.db1 = np.zeros_like(self.b1)
        self.dW2 = np.zeros_like(self.W2)
        self.db2 = np.zeros_like(self.b2)

        self.cache = None

    def forward(self, x):
        """
        x: (N,T,D)
        """
        N, T, D = x.shape
        H = self.W1.shape[1]

        x_flat = x.reshape(N * T, D)      # (NT,D)
        h1 = x_flat @ self.W1 + self.b1   # (NT,H)
        h1_relu = np.maximum(0.0, h1)     # ReLU
        y_flat = h1_relu @ self.W2 + self.b2  # (NT,D)

        y = y_flat.reshape(N, T, D)

        self.cache = (x, x_flat, h1, h1_relu)
        return y

    def backward(self, dy):
        """
        dy: (N,T,D)
        return: dx: (N,T,D)
        """
        x, x_flat, h1, h1_relu = self.cache
        N, T, D = x.shape
        H = self.W1.shape[1]

        dy_flat = dy.reshape(N * T, D)    # (NT,D)

        # y_flat = h1_relu W2 + b2
        self.dW2 = h1_relu.T @ dy_flat    # (H,D)
        self.db2 = dy_flat.sum(axis=0)    # (D,)

        dh1_relu = dy_flat @ self.W2.T    # (NT,H)
        dh1 = dh1_relu * (h1 > 0.0)       # ReLU backward

        self.dW1 = x_flat.T @ dh1         # (D,H)
        self.db1 = dh1.sum(axis=0)        # (H,)

        dx_flat = dh1 @ self.W1.T         # (NT,D)
        dx = dx_flat.reshape(N, T, D)
        return dx

    def params_and_grads(self):
        params = [self.W1, self.b1, self.W2, self.b2]
        grads  = [self.dW1, self.db1, self.dW2, self.db2]
        return params, grads


# ============================================================
# 5. Sinusoidal Positional Encoding (NP 版, 无参数)
# ============================================================
class PositionalEncodingNP:
    """
    正弦位置编码，和 torch 版公式一样：

      PE[pos, 2i]   = sin(pos / 10000^(2i/D))
      PE[pos, 2i+1] = cos(pos / 10000^(2i/D))
    """

    def __init__(self, model_dim, max_len=5000):
        self.D = model_dim
        self.max_len = max_len

        pe = np.zeros((max_len, model_dim), dtype=np.float32)
        position = np.arange(0, max_len).reshape(-1, 1).astype(np.float32)  # (L,1)
        div_term = np.exp(
            np.arange(0, model_dim, 2).astype(np.float32) *
            (-np.log(10000.0) / model_dim)
        )  # (D/2,)

        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)

        self.pe = pe  # (L,D)

    def forward(self, x):
        """
        x: (N,T,D)
        return: x + pe[:T]
        """
        N, T, D = x.shape
        pe_T = self.pe[:T]       # (T,D)
        return x + pe_T[None, :, :]  # broadcast (1,T,D)


# ============================================================
# 6. Transformer Encoder Block (LN -> MHA -> + -> LN -> FFN -> +)
# ============================================================
class TransformerEncoderBlockNP:
    """
    对应 torch 版的 TransformerEncoderBlock:

      x -> LN1 -> MHA -> +x -> LN2 -> FFN -> + -> out
    """

    def __init__(self, model_dim, num_heads, ffn_hidden_dim,
                 weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self.D = model_dim
        self.self_attn = MultiHeadAttentionNP(model_dim, num_heads,
                                              weight_scale=weight_scale,
                                              seed=seed)
        self.ffn = PositionwiseFFNNP(model_dim, ffn_hidden_dim,
                                     weight_scale=weight_scale,
                                     seed=seed)
        self.ln1 = LayerNormNP(model_dim)
        self.ln2 = LayerNormNP(model_dim)

        self.cache = None

    def forward(self, x, mask=None):
        """
        x: (N,T,D)
        mask: (N,1,T,T) 或 None
        """
        # LN1
        x_norm = self.ln1.forward(x)          # (N,T,D)
        # Self-Attn
        attn_out, attn = self.self_attn.forward(x_norm, x_norm, x_norm, mask)  # (N,T,D)
        h = x + attn_out                      # 残差1

        # LN2
        h_norm = self.ln2.forward(h)          # (N,T,D)
        # FFN
        ffn_out = self.ffn.forward(h_norm)    # (N,T,D)
        y = h + ffn_out                       # 残差2

        self.cache = (x, x_norm, attn_out, h, h_norm, ffn_out, mask, attn)
        return y, attn

    def backward(self, dy):
        """
        dy: (N,T,D)
        return: dx: (N,T,D)
        """
        (x, x_norm, attn_out, h, h_norm, ffn_out, mask, attn) = self.cache

        # y = h + ffn_out
        dh_from_res2 = dy         # (N,T,D)
        dffn_out = dy             # (N,T,D)

        # FFN backward
        dh_norm = self.ffn.backward(dffn_out)  # (N,T,D)

        # h_norm = LN2(h)
        dh2 = self.ln2.backward(dh_norm) + dh_from_res2  # (N,T,D)

        # h = x + attn_out
        dx_from_res1 = dh2
        dattn_out = dh2

        # self-attn backward
        dx_norm, _, _ = self.self_attn.backward(dattn_out)  # 都是 (N,T,D)

        # x_norm = LN1(x)
        dx = self.ln1.backward(dx_norm) + dx_from_res1      # (N,T,D)
        return dx

    def params_and_grads(self):
        params_sa, grads_sa = self.self_attn.params_and_grads()
        params_ffn, grads_ffn = self.ffn.params_and_grads()
        params_ln1, grads_ln1 = self.ln1.params_and_grads()
        params_ln2, grads_ln2 = self.ln2.params_and_grads()

        params = params_sa + params_ffn + params_ln1 + params_ln2
        grads  = grads_sa  + grads_ffn  + grads_ln1  + grads_ln2
        return params, grads


# ============================================================
# 7. Transformer Encoder (多层堆叠，输入已是 embedding)
# ============================================================
class TransformerEncoderNP:
    """
    np 版 Encoder：

      输入: X_emb (N,T,D)   (已经 embedding 好)
      PE:   Sinusoidal
      L 层 encoder block 堆叠
    """

    def __init__(self, model_dim, num_layers, num_heads,
                 ffn_hidden_dim, max_len=512,
                 weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self.D = model_dim
        self.num_layers = num_layers

        self.pos_encoding = PositionalEncodingNP(model_dim, max_len=max_len)
        self.layers = [
            TransformerEncoderBlockNP(model_dim, num_heads, ffn_hidden_dim,
                                      weight_scale=weight_scale, seed=seed)
            for _ in range(num_layers)
        ]

        self.cache = None

    def forward(self, X, mask=None):
        """
        X: (N,T,D) 已经 embed 好的输入
        mask: (N,1,T,T) 或 None
        """
        # 加位置编码
        X_pe = self.pos_encoding.forward(X)   # (N,T,D)

        attn_list = []
        h = X_pe
        for layer in self.layers:
            h, attn = layer.forward(h, mask)
            attn_list.append(attn)

        self.cache = (X, X_pe, mask, attn_list)
        return h, attn_list  # h: (N,T,D)

    def backward(self, dH):
        """
        对最终输出 h 的梯度，向前层传播。
        dH: (N,T,D)
        return: dX: (N,T,D)
        """
        X, X_pe, mask, attn_list = self.cache

        dh = dH
        # 反向过多层 block
        for layer in reversed(self.layers):
            dh = layer.backward(dh)

        # pos_encoding 是常数，不需要参数梯度，dX = dh
        dX = dh
        return dX

    def params_and_grads(self):
        params = []
        grads = []
        for layer in self.layers:
            p, g = layer.params_and_grads()
            params += p
            grads += g
        return params, grads


def make_causal_mask_np(batch_size, tgt_len):
    """
    生成 decoder 的 causal mask（只看见自己和之前的 token）：
      mask[n, 0, i, j] = 1  if j <= i else 0

    返回: (N, 1, L, L)
    """
    base = np.tril(np.ones((tgt_len, tgt_len), dtype=np.float32))  # (L,L)
    mask = np.broadcast_to(base, (batch_size, 1, tgt_len, tgt_len))  # (N,1,L,L)
    return mask

class TransformerDecoderBlockNP:
    """
    对应 torch 版 TransformerDecoderBlock：

      输入:
        x      : (N, T_tgt, D)    当前 decoder states
        memory : (N, T_src, D)    encoder 输出
        tgt_mask   : (N,1,T_tgt,T_tgt)  masked self-attn 用
        memory_mask: (N,1,T_tgt,T_src)  cross-attn 用

      结构:
        1) x_norm   = LN1(x)
           self_out = SelfAttn(x_norm, x_norm, x_norm, tgt_mask)
           h1       = x + self_out

        2) h1_norm  = LN2(h1)
           cross    = CrossAttn(h1_norm, memory, memory, memory_mask)
           h2       = h1 + cross

        3) h2_norm  = LN3(h2)
           ffn_out  = FFN(h2_norm)
           y        = h2 + ffn_out
    """

    def __init__(self, model_dim, num_heads, ffn_hidden_dim,
                 weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self.D = model_dim
        self.self_attn = MultiHeadAttentionNP(model_dim, num_heads,
                                              weight_scale=weight_scale,
                                              seed=seed)
        self.cross_attn = MultiHeadAttentionNP(model_dim, num_heads,
                                               weight_scale=weight_scale,
                                               seed=seed)
        self.ffn = PositionwiseFFNNP(model_dim, ffn_hidden_dim,
                                     weight_scale=weight_scale,
                                     seed=seed)

        self.ln1 = LayerNormNP(model_dim)
        self.ln2 = LayerNormNP(model_dim)
        self.ln3 = LayerNormNP(model_dim)

        self.cache = None

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
        """
        x      : (N,T_tgt,D)
        memory : (N,T_src,D)
        tgt_mask   : (N,1,T_tgt,T_tgt) 或 None
        memory_mask: (N,1,T_tgt,T_src) 或 None

        return:
          y         : (N,T_tgt,D)
          self_attn : (N,h,T_tgt,T_tgt)  (如果你要可视化，可从 self_attn 里取)
          cross_attn: (N,h,T_tgt,T_src)
        """
        # 1) masked self-attn
        x_norm = self.ln1.forward(x)                          # (N,T_tgt,D)
        self_out, self_attn = self.self_attn.forward(
            x_norm, x_norm, x_norm, tgt_mask
        )                                                      # (N,T_tgt,D)
        h1 = x + self_out                                      # 残差 1

        # 2) cross-attn
        h1_norm = self.ln2.forward(h1)                        # (N,T_tgt,D)
        cross_out, cross_attn = self.cross_attn.forward(
            h1_norm, memory, memory, memory_mask
        )                                                      # (N,T_tgt,D)
        h2 = h1 + cross_out                                    # 残差 2

        # 3) FFN
        h2_norm = self.ln3.forward(h2)
        ffn_out = self.ffn.forward(h2_norm)
        y = h2 + ffn_out                                       # 残差 3

        self.cache = (x, x_norm,
                      self_out, h1, h1_norm,
                      cross_out, h2, h2_norm,
                      ffn_out, memory,
                      tgt_mask, memory_mask)
        return y, self_attn, cross_attn

    def backward(self, dy):
        """
        dy: (N,T_tgt,D) = dL/dy
        返回:
          dx      : (N,T_tgt,D) = dL/dx
          dmemory : (N,T_src,D) = dL/d(memory)
        """
        (x, x_norm,
         self_out, h1, h1_norm,
         cross_out, h2, h2_norm,
         ffn_out, memory,
         tgt_mask, memory_mask) = self.cache

        N, T_tgt, D = x.shape
        N, T_src, _ = memory.shape

        # -----------------------------------------
        # 3) y = h2 + ffn_out
        # -----------------------------------------
        dh2_from_res3 = dy            # (N,T,D)
        dffn_out = dy                 # (N,T,D)

        # FFN backward
        dh2_norm = self.ffn.backward(dffn_out)            # (N,T,D)

        # h2_norm = LN3(h2)
        dh2_from_ln3 = self.ln3.backward(dh2_norm)        # (N,T,D)

        dh2 = dh2_from_res3 + dh2_from_ln3                # (N,T,D)

        # -----------------------------------------
        # 2) h2 = h1 + cross_out
        # -----------------------------------------
        dh1_from_res2 = dh2
        dcross_out = dh2                                  # (N,T,D)

        # cross_out = CrossAttn(h1_norm, memory, memory)
        d_h1_norm, d_mem_from_k, d_mem_from_v = self.cross_attn.backward(dcross_out)
        d_memory = d_mem_from_k + d_mem_from_v            # (N,T_src,D)

        # h1_norm = LN2(h1)
        dh1_from_ln2 = self.ln2.backward(d_h1_norm)

        dh1 = dh1_from_res2 + dh1_from_ln2                # (N,T,D)

        # -----------------------------------------
        # 1) h1 = x + self_out
        # -----------------------------------------
        dx_from_res1 = dh1
        dself_out = dh1                                   # (N,T,D)

        # self_out = SelfAttn(x_norm, x_norm, x_norm)
        d_q, d_k, d_v = self.self_attn.backward(dself_out)
        d_x_norm_self = d_q + d_k + d_v                   # x_norm 同时作为 Q,K,V

        # x_norm = LN1(x)
        dx_from_ln1 = self.ln1.backward(d_x_norm_self)    # (N,T,D)

        dx = dx_from_res1 + dx_from_ln1                   # (N,T,D)

        return dx, d_memory

    def params_and_grads(self):
        params_sa, grads_sa = self.self_attn.params_and_grads()
        params_ca, grads_ca = self.cross_attn.params_and_grads()
        params_ffn, grads_ffn = self.ffn.params_and_grads()
        params_ln1, grads_ln1 = self.ln1.params_and_grads()
        params_ln2, grads_ln2 = self.ln2.params_and_grads()
        params_ln3, grads_ln3 = self.ln3.params_and_grads()

        params = params_sa + params_ca + params_ffn + params_ln1 + params_ln2 + params_ln3
        grads  = grads_sa  + grads_ca  + grads_ffn  + grads_ln1  + grads_ln2  + grads_ln3
        return params, grads


class TransformerDecoderNP:
    """
    np 版 Decoder 堆叠：

      输入:
        tgt   : (N,T_tgt,D)   已经是 embedding / feature
        memory: (N,T_src,D)   encoder 输出
        tgt_mask   : (N,1,T_tgt,T_tgt)  (通常 causal mask + padding)
        memory_mask: (N,1,T_tgt,T_src)  (通常根据 src padding 展开)

      结构:
        tgt_pe = tgt + PE
        h = tgt_pe
        for 每层:
           h, self_attn, cross_attn = block(h, memory, tgt_mask, memory_mask)
    """

    def __init__(self, model_dim, num_layers,
                 num_heads, ffn_hidden_dim,
                 max_len=512, weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self.D = model_dim
        self.num_layers = num_layers

        self.pos_encoding = PositionalEncodingNP(model_dim, max_len=max_len)
        self.layers = [
            TransformerDecoderBlockNP(model_dim, num_heads, ffn_hidden_dim,
                                      weight_scale=weight_scale, seed=seed)
            for _ in range(num_layers)
        ]

        self.cache = None

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None):
        """
        tgt      : (N,T_tgt,D)
        memory   : (N,T_src,D)
        tgt_mask : (N,1,T_tgt,T_tgt) 或 None
        memory_mask: (N,1,T_tgt,T_src) 或 None

        return:
          out          : (N,T_tgt,D)
          self_attns   : list[len=num_layers] of (N,h,T_tgt,T_tgt)
          cross_attns  : list[len=num_layers] of (N,h,T_tgt,T_src)
        """
        N, T_tgt, D = tgt.shape

        tgt_pe = self.pos_encoding.forward(tgt)   # (N,T_tgt,D)

        h = tgt_pe
        self_attns = []
        cross_attns = []

        for block in self.layers:
            h, self_a, cross_a = block.forward(h, memory, tgt_mask, memory_mask)
            self_attns.append(self_a)
            cross_attns.append(cross_a)

        self.cache = (tgt, tgt_pe, memory, tgt_mask, memory_mask)
        return h, self_attns, cross_attns

    def backward(self, dY, d_memory_from_top=None):
        """
        dY: (N,T_tgt,D) = dL/d(decoder_output)
        d_memory_from_top: (N,T_src,D)，如果上游还有别的对 memory 的梯度（一般可以 None）

        返回:
          d_tgt   : (N,T_tgt,D)
          d_memory: (N,T_src,D)
        """
        tgt, tgt_pe, memory, tgt_mask, memory_mask = self.cache
        N, T_tgt, D = tgt.shape
        N, T_src, _ = memory.shape

        if d_memory_from_top is None:
            d_memory_total = np.zeros_like(memory)
        else:
            d_memory_total = d_memory_from_top.copy()

        dh = dY
        # 从最后一层往前走
        for block in reversed(self.layers):
            dh, dmem = block.backward(dh)
            d_memory_total += dmem

        # pos_encoding 对输入只是加常数，不含可训练参数，
        # 所以 d_tgt = dh
        d_tgt = dh
        return d_tgt, d_memory_total

    def params_and_grads(self):
        params = []
        grads = []
        for block in self.layers:
            p, g = block.params_and_grads()
            params += p
            grads += g
        return params, grads
    

# ============================================================
# 8. TransformerClassifierNP：序列分类
# ============================================================
class TransformerClassifierNP:
    """
    np 版 Transformer 文本分类：

      输入: X: (N,T,D_in)
      1) 线性投影到 model_dim
      2) TransformerEncoderNP
      3) 对时间做 mean pooling
      4) 全连接 -> scores (N,C)
    """

    def __init__(self, input_dim, model_dim, num_layers,
                 num_heads, ffn_hidden_dim, num_classes,
                 max_len=512, weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self.input_dim = input_dim
        self.model_dim = model_dim
        self.num_classes = num_classes

        D_in = input_dim
        D = model_dim
        C = num_classes

        # 输入投影到 model_dim
        self.W_in = np.random.randn(D_in, D) * weight_scale
        self.b_in = np.zeros(D, dtype=np.float32)

        self.dW_in = np.zeros_like(self.W_in)
        self.db_in = np.zeros_like(self.b_in)

        # Encoder
        self.encoder = TransformerEncoderNP(
            model_dim=D,
            num_layers=num_layers,
            num_heads=num_heads,
            ffn_hidden_dim=ffn_hidden_dim,
            max_len=max_len,
            weight_scale=weight_scale,
            seed=seed,
        )

        # 分类头
        self.W_cls = np.random.randn(D, C) * weight_scale
        self.b_cls = np.zeros(C, dtype=np.float32)

        self.dW_cls = np.zeros_like(self.W_cls)
        self.db_cls = np.zeros_like(self.b_cls)

        self.cache = None

    def forward(self, X_in, mask=None):
        """
        X_in: (N,T,D_in)
        mask: (N,1,T,T) 或 None (如果你有 padding，可以自己构造)
        return: scores: (N,C)
        """
        N, T, D_in = X_in.shape

        # 输入线性
        X = X_in @ self.W_in + self.b_in  # (N,T,D)

        # Encoder
        H, attn_list = self.encoder.forward(X, mask)  # (N,T,D)

        # mean pooling
        h_pool = H.mean(axis=1)  # (N,D)

        # 分类头
        scores = h_pool @ self.W_cls + self.b_cls  # (N,C)

        self.cache = (X_in, X, H, h_pool, mask)
        return scores

    def backward(self, dscores):
        """
        dscores: (N,C)
        return: dX_in: (N,T,D_in)
        """
        X_in, X, H, h_pool, mask = self.cache
        N, T, D_in = X_in.shape
        D = self.model_dim

        # 分类头
        self.dW_cls = h_pool.T @ dscores          # (D,C)
        self.db_cls = dscores.sum(axis=0)         # (C,)

        dh_pool = dscores @ self.W_cls.T          # (N,D)

        # h_pool = mean_t H
        dH = np.zeros_like(H)                     # (N,T,D)
        dH[:] = dh_pool[:, None, :] / T

        # 通过 encoder 反传
        dX = self.encoder.backward(dH)            # (N,T,D)

        # X = X_in W_in + b_in
        X_in_flat = X_in.reshape(N * T, D_in)
        dX_flat = dX.reshape(N * T, D)

        self.dW_in = X_in_flat.T @ dX_flat        # (D_in,D)
        self.db_in = dX_flat.sum(axis=0)          # (D,)

        dX_in_flat = dX_flat @ self.W_in.T        # (N*T,D_in)
        dX_in = dX_in_flat.reshape(N, T, D_in)
        return dX_in

    def params_and_grads(self):
        params_enc, grads_enc = self.encoder.params_and_grads()
        params = [self.W_in, self.b_in] + params_enc + [self.W_cls, self.b_cls]
        grads  = [self.dW_in, self.db_in] + grads_enc + [self.dW_cls, self.db_cls]
        return params, grads
    
    
class TransformerSeq2SeqNP:
    """
    非常简化的 np 版 Transformer Seq2Seq:

      输入:
        src: (N, T_src, D_in_src)   encoder 输入特征
        tgt: (N, T_tgt, D_in_tgt)   decoder 输入特征 (已 shift 好)

      输出:
        logits: (N, T_tgt, V)       V 是 target vocab size 或任意输出维度

    这里不做 embedding / one-hot，只假设 src/tgt 已经是连续向量。
    """

    def __init__(
        self,
        src_input_dim,
        tgt_input_dim,
        model_dim,
        num_layers,
        num_heads,
        ffn_hidden_dim,
        tgt_vocab_size,
        max_len=512,
        weight_scale=0.01,
        seed=None,
    ):
        if seed is not None:
            np.random.seed(seed)

        self.src_input_dim = src_input_dim
        self.tgt_input_dim = tgt_input_dim
        self.model_dim = model_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.ffn_hidden_dim = ffn_hidden_dim
        self.tgt_vocab_size = tgt_vocab_size
        self.max_len = max_len

        D_src_in = src_input_dim
        D_tgt_in = tgt_input_dim
        D = model_dim
        V = tgt_vocab_size

        # -------- 输入线性投影到 model_dim D --------
        self.W_src_in = np.random.randn(D_src_in, D) * weight_scale
        self.b_src_in = np.zeros(D, dtype=np.float32)

        self.W_tgt_in = np.random.randn(D_tgt_in, D) * weight_scale
        self.b_tgt_in = np.zeros(D, dtype=np.float32)

        self.dW_src_in = np.zeros_like(self.W_src_in)
        self.db_src_in = np.zeros_like(self.b_src_in)
        self.dW_tgt_in = np.zeros_like(self.W_tgt_in)
        self.db_tgt_in = np.zeros_like(self.b_tgt_in)

        # -------- Encoder / Decoder（np 版） --------
        self.encoder = TransformerEncoderNP(
            model_dim=D,
            num_layers=num_layers,
            num_heads=num_heads,
            ffn_hidden_dim=ffn_hidden_dim,
            max_len=max_len,
            weight_scale=weight_scale,
            seed=seed,
        )
        self.decoder = TransformerDecoderNP(
            model_dim=D,
            num_layers=num_layers,
            num_heads=num_heads,
            ffn_hidden_dim=ffn_hidden_dim,
            max_len=max_len,
            weight_scale=weight_scale,
            seed=seed,
        )

        # -------- 输出线性层到 vocab 维度 V --------
        self.W_out = np.random.randn(D, V) * weight_scale
        self.b_out = np.zeros(V, dtype=np.float32)

        self.dW_out = np.zeros_like(self.W_out)
        self.db_out = np.zeros_like(self.b_out)

        # cache
        self.cache = None

    def forward(self, src, tgt, tgt_mask=None, memory_mask=None):
        """
        src: (N, T_src, D_in_src)
        tgt: (N, T_tgt, D_in_tgt)

        tgt_mask:    (N,1,T_tgt,T_tgt)  一般为 causal mask + padding mask
        memory_mask: (N,1,T_tgt,T_src)  一般由 src padding 展开，这里可以先 None
        """
        N, T_src, D_in_src = src.shape
        N, T_tgt, D_in_tgt = tgt.shape
        D = self.model_dim

        # 1) 输入投影到 d_model
        src_emb = src @ self.W_src_in + self.b_src_in    # (N,T_src,D)
        tgt_emb = tgt @ self.W_tgt_in + self.b_tgt_in    # (N,T_tgt,D)

        # 2) Encoder: src_emb -> memory
        #   注意: 这里为了简化，没有对 src 做 self-attn mask
        memory, enc_attns = self.encoder.forward(src_emb, mask=None)  # (N,T_src,D)

        # 3) 如果没给 tgt_mask，就使用 causal mask
        if tgt_mask is None:
            tgt_mask = make_causal_mask_np(N, T_tgt)      # (N,1,T_tgt,T_tgt)

        # 4) Decoder: tgt_emb + memory -> dec_out
        dec_out, self_attns, cross_attns = self.decoder.forward(
            tgt_emb, memory, tgt_mask, memory_mask
        )                                                  # (N,T_tgt,D)

        # 5) 输出层
        logits = dec_out @ self.W_out + self.b_out         # (N,T_tgt,V)

        # 保存中间量以便 backward
        self.cache = (
            src, tgt,          # 原始输入
            src_emb, tgt_emb,  # 投影后的 embedding
            memory, dec_out,   # encoder 输出 & decoder 输出
            tgt_mask, memory_mask
        )
        return logits

    def backward(self, dlogits):
        """
        dlogits: (N,T_tgt,V) = dL/d(logits)

        返回:
          d_src: (N,T_src,D_in_src)
          d_tgt: (N,T_tgt,D_in_tgt)
        """
        (src, tgt,
         src_emb, tgt_emb,
         memory, dec_out,
         tgt_mask, memory_mask) = self.cache

        N, T_src, D_in_src = src.shape
        N, T_tgt, D_in_tgt = tgt.shape
        D = self.model_dim
        V = self.tgt_vocab_size

        # -------- 5) logits = dec_out W_out + b_out --------
        dec_out_flat = dec_out.reshape(N * T_tgt, D)       # (NT,D)
        dlogits_flat = dlogits.reshape(N * T_tgt, V)       # (NT,V)

        self.dW_out = dec_out_flat.T @ dlogits_flat        # (D,V)
        self.db_out = dlogits_flat.sum(axis=0)             # (V,)

        ddec_out_flat = dlogits_flat @ self.W_out.T        # (NT,D)
        ddec_out = ddec_out_flat.reshape(N, T_tgt, D)      # (N,T_tgt,D)

        # -------- 4) dec_out = Decoder(tgt_emb, memory) --------
        # decoder.backward 会把梯度传回 tgt_emb 和 memory
        d_tgt_emb, d_memory_from_dec = self.decoder.backward(
            ddec_out, d_memory_from_top=None
        )                                                   # (N,T_tgt,D), (N,T_src,D)

        # -------- 2) memory = Encoder(src_emb) --------
        d_src_emb = self.encoder.backward(d_memory_from_dec)  # (N,T_src,D)

        # -------- 1) src_emb = src W_src_in + b_src_in --------
        src_flat = src.reshape(N * T_src, D_in_src)        # (N*T_src, D_in_src)
        d_src_emb_flat = d_src_emb.reshape(N * T_src, D)   # (N*T_src, D)

        self.dW_src_in = src_flat.T @ d_src_emb_flat       # (D_in_src,D)
        self.db_src_in = d_src_emb_flat.sum(axis=0)        # (D,)

        d_src_flat = d_src_emb_flat @ self.W_src_in.T      # (N*T_src, D_in_src)
        d_src = d_src_flat.reshape(N, T_src, D_in_src)     # (N,T_src,D_in_src)

        # -------- tgt_emb = tgt W_tgt_in + b_tgt_in --------
        tgt_flat = tgt.reshape(N * T_tgt, D_in_tgt)        # (N*T_tgt, D_in_tgt)
        d_tgt_emb_flat = d_tgt_emb.reshape(N * T_tgt, D)   # (N*T_tgt, D)

        self.dW_tgt_in = tgt_flat.T @ d_tgt_emb_flat       # (D_in_tgt,D)
        self.db_tgt_in = d_tgt_emb_flat.sum(axis=0)        # (D,)

        d_tgt_flat = d_tgt_emb_flat @ self.W_tgt_in.T      # (N*T_tgt, D_in_tgt)
        d_tgt = d_tgt_flat.reshape(N, T_tgt, D_in_tgt)     # (N,T_tgt,D_in_tgt)

        return d_src, d_tgt

    def params_and_grads(self):
        params_enc, grads_enc = self.encoder.params_and_grads()
        params_dec, grads_dec = self.decoder.params_and_grads()

        params = [
            self.W_src_in, self.b_src_in,
            self.W_tgt_in, self.b_tgt_in,
        ] + params_enc + params_dec + [
            self.W_out, self.b_out,
        ]

        grads = [
            self.dW_src_in, self.db_src_in,
            self.dW_tgt_in, self.db_tgt_in,
        ] + grads_enc + grads_dec + [
            self.dW_out, self.db_out,
        ]

        return params, grads
    
    
if __name__ == "__main__":
    from Optimizers.sgd import SGD
    from Losses.classification.cross_entropy_loss import cross_entropy_loss, cross_entropy_grad

    np.random.seed(0)
    N, T, D_in, D_model, H, C = 128, 10, 16, 64, 4, 3

    X = np.random.randn(N, T, D_in).astype(np.float32)
    y = np.random.randint(0, C, size=(N,), dtype=np.int64)

    model = TransformerClassifierNP(
        input_dim=D_in,
        model_dim=D_model,
        num_layers=1,           # 考试用写一层就够了
        num_heads=H,
        ffn_hidden_dim=4*D_model,
        num_classes=C,
        max_len=T,
        seed=42,
    )
    optim = SGD(lr=0.1)

    for epoch in range(20):
        scores = model.forward(X)              # (N,C)
        loss, _ = cross_entropy_loss(scores, y)
        dscores = cross_entropy_grad(scores, y)

        model.backward(dscores)
        params, grads = model.params_and_grads()
        optim.step(params, grads)

        preds = np.argmax(scores, axis=1)
        acc = (preds == y).mean()
        print(f"Epoch {epoch+1:02d}: loss={loss:.4f}, acc={acc:.3f}")
        
        
# if __name__ == "__main__":
#     from Optimizers.sgd import SGD
#     from Losses.classification.cross_entropy_loss import cross_entropy_loss, cross_entropy_grad

#     np.random.seed(0)

#     N, T_src, T_tgt = 32, 8, 10
#     D_src_in, D_tgt_in = 16, 16
#     D_model = 32
#     H, L = 4, 1
#     V = 20   # vocab size

#     # toy 连续特征 + 离散 label（tgt_y 用于 CE）
#     src = np.random.randn(N, T_src, D_src_in).astype(np.float32)
#     tgt_in = np.random.randn(N, T_tgt, D_tgt_in).astype(np.float32)
#     tgt_y = np.random.randint(0, V, size=(N, T_tgt), dtype=np.int64)  # 每个位置一个类

#     model = TransformerSeq2SeqNP(
#         src_input_dim=D_src_in,
#         tgt_input_dim=D_tgt_in,
#         model_dim=D_model,
#         num_layers=L,
#         num_heads=H,
#         ffn_hidden_dim=4 * D_model,
#         tgt_vocab_size=V,
#         max_len=max(T_src, T_tgt),
#         weight_scale=0.01,
#         seed=42,
#     )
#     optim = SGD(lr=0.1)

#     for epoch in range(10):
#         logits = model.forward(src, tgt_in)     # (N,T_tgt,V)

#         # 展平时间维做 CE： (N*T_tgt, V), (N*T_tgt,)
#         N_, T_ = N, T_tgt
#         scores_flat = logits.reshape(N_ * T_, V)
#         y_flat = tgt_y.reshape(N_ * T_)

#         loss, _ = cross_entropy_loss(scores_flat, y_flat)
#         dscores_flat = cross_entropy_grad(scores_flat, y_flat)
#         dlogits = dscores_flat.reshape(N_, T_, V)

#         d_src, d_tgt = model.backward(dlogits)
#         params, grads = model.params_and_grads()
#         optim.step(params, grads)

#         print(f"Epoch {epoch+1:02d}, loss={loss:.4f}")
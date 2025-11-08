import numpy as np
from Optimizers.sgd import SGD
from Losses.classification.cross_entropy_loss import cross_entropy_loss, cross_entropy_grad


# ============================================================
# 通用：单层 RNN 序列前向 & 反向（BPTT）
# ============================================================
def rnn_forward(X, Wx, Wh, b, h0=None):
    """
    X : (N, T, D)
    Wx: (D, H)
    Wh: (H, H)
    b : (H,)
    h0: (N, H) or None

    返回:
      hs:    (N, T, H)   所有时间步 hidden
      h_last:(N, H)      最后一步 hidden
      cache: 反向用到的中间量
    """
    N, T, D = X.shape
    H = Wh.shape[0]

    hs = np.zeros((N, T, H), dtype=np.float32)
    if h0 is None:
        h_prev = np.zeros((N, H), dtype=np.float32)
    else:
        h_prev = h0

    for t in range(T):
        x_t = X[:, t, :]               # (N, D)
        h_t = np.tanh(x_t @ Wx + h_prev @ Wh + b)  # (N, H)
        hs[:, t, :] = h_t
        h_prev = h_t

    cache = (X, Wx, Wh, b, hs)
    h_last = h_prev
    return hs, h_last, cache


def rnn_backward(dh, cache):
    """
    通用 RNN BPTT.

    dh: (N, T, H)
        dL/dh_t，对每个时间步的 hidden 的梯度（可能有的时间步是 0）

    cache: rnn_forward 返回的 cache

    返回:
      dX:  (N, T, D)
      dWx: (D, H)
      dWh: (H, H)
      db:  (H,)
    """
    X, Wx, Wh, b, hs = cache
    N, T, D = X.shape
    H = Wh.shape[0]

    dX = np.zeros_like(X)
    dWx = np.zeros_like(Wx)
    dWh = np.zeros_like(Wh)
    db  = np.zeros_like(b)

    dh_next = np.zeros((N, H), dtype=np.float32)

    for t in reversed(range(T)):
        h_t = hs[:, t, :]                         # (N,H)
        h_prev = np.zeros_like(h_t) if t == 0 else hs[:, t-1, :]
        x_t = X[:, t, :]

        # 当前时间步对 h_t 的总梯度
        dh_total = dh[:, t, :] + dh_next          # (N,H)

        # h_t = tanh(z_t)
        dtanh = dh_total * (1.0 - h_t ** 2)       # (N,H)

        dWx += x_t.T @ dtanh                      # (D,H)
        dWh += h_prev.T @ dtanh                   # (H,H)
        db  += dtanh.sum(axis=0)                  # (H,)

        dX[:, t, :] = dtanh @ Wx.T                # (N,D)
        dh_next = dtanh @ Wh.T                    # 传回 h_{t-1}

    return dX, dWx, dWh, db


# ============================================================
# 单向 RNN 分类器：SimpleRNNClassifierNP
# ============================================================
class RNNClassifierNP:
    """
    单向 RNN 序列分类器（和前面的 RNNClassifier 结构一样）:
      h_t = tanh(x_t Wx + h_{t-1} Wh + b_h)
      scores = h_T Wo + b_o
    """

    def __init__(self, input_dim, hidden_dim, num_classes, weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        D, H, C = input_dim, hidden_dim, num_classes

        # RNN 参数
        self.Wx = np.random.randn(D, H) * weight_scale
        self.Wh = np.random.randn(H, H) * weight_scale
        self.bh = np.zeros(H, dtype=np.float32)

        # 分类头
        self.Wo = np.random.randn(H, C) * weight_scale
        self.bo = np.zeros(C, dtype=np.float32)

        # 梯度
        self.dWx = np.zeros_like(self.Wx)
        self.dWh = np.zeros_like(self.Wh)
        self.dbh = np.zeros_like(self.bh)
        self.dWo = np.zeros_like(self.Wo)
        self.dbo = np.zeros_like(self.bo)

        self.cache_rnn = None
        self.cache_h_last = None

    def forward(self, X):
        """
        X: (N, T, D)
        return: scores: (N, C)
        """
        hs, h_last, cache = rnn_forward(X, self.Wx, self.Wh, self.bh)
        scores = h_last @ self.Wo + self.bo
        self.cache_rnn = cache
        self.cache_h_last = h_last
        return scores

    def backward(self, dscores):
        """
        dscores: (N, C) = dL/dscores
        返回 dX: (N, T, D)
        """
        h_last = self.cache_h_last
        # 分类层梯度
        self.dWo = h_last.T @ dscores          # (H,C)
        self.dbo = dscores.sum(axis=0)         # (C,)
        # 传回 h_T
        dh_last = dscores @ self.Wo.T          # (N,H)

        # 构造对所有时间步 hidden 的梯度 dh
        X, Wx, Wh, b, hs = self.cache_rnn
        N, T, D = X.shape
        dh = np.zeros_like(hs)                 # (N,T,H)
        dh[:, T-1, :] = dh_last                # 只最后一步非 0

        dX, self.dWx, self.dWh, self.dbh = rnn_backward(dh, self.cache_rnn)
        return dX

    def params_and_grads(self):
        params = [self.Wx, self.Wh, self.bh, self.Wo, self.bo]
        grads  = [self.dWx, self.dWh, self.dbh, self.dWo, self.dbo]
        return params, grads


# ============================================================
# 双向 RNN 分类器：BiRNNClassifierNP
# ============================================================
class BiRNNClassifierNP:
    """
    双向 RNN 分类器:
      forward RNN + backward RNN，在特征维上拼接两个方向的最后 hidden。
    """

    def __init__(self, input_dim, hidden_dim, num_classes, weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        D, H, C = input_dim, hidden_dim, num_classes

        # forward 方向参数
        self.Wx_f = np.random.randn(D, H) * weight_scale
        self.Wh_f = np.random.randn(H, H) * weight_scale
        self.bh_f = np.zeros(H, dtype=np.float32)

        # backward 方向参数（在反向序列上跑）
        self.Wx_b = np.random.randn(D, H) * weight_scale
        self.Wh_b = np.random.randn(H, H) * weight_scale
        self.bh_b = np.zeros(H, dtype=np.float32)

        # 分类头，输入维度 2H
        self.Wo = np.random.randn(2 * H, C) * weight_scale
        self.bo = np.zeros(C, dtype=np.float32)

        # 梯度
        self.dWx_f = np.zeros_like(self.Wx_f)
        self.dWh_f = np.zeros_like(self.Wh_f)
        self.dbh_f = np.zeros_like(self.bh_f)

        self.dWx_b = np.zeros_like(self.Wx_b)
        self.dWh_b = np.zeros_like(self.Wh_b)
        self.dbh_b = np.zeros_like(self.bh_b)

        self.dWo = np.zeros_like(self.Wo)
        self.dbo = np.zeros_like(self.bo)

        self.cache_f = None
        self.cache_b = None
        self.cache_h_last_f = None
        self.cache_h_last_b = None
        self.cache_h_cat = None

    def forward(self, X):
        """
        X: (N, T, D)
        return: scores: (N, C)
        """
        # forward
        hs_f, h_last_f, cache_f = rnn_forward(X, self.Wx_f, self.Wh_f, self.bh_f)

        # backward: 在反转后的序列上跑 forward RNN
        X_rev = X[:, ::-1, :]                      # (N,T,D)
        hs_b, h_last_b, cache_b = rnn_forward(X_rev, self.Wx_b, self.Wh_b, self.bh_b)

        # 拼接两个方向的最终 hidden
        h_cat = np.concatenate([h_last_f, h_last_b], axis=1)   # (N,2H)
        scores = h_cat @ self.Wo + self.bo                     # (N,C)

        self.cache_f = cache_f
        self.cache_b = cache_b
        self.cache_h_last_f = h_last_f
        self.cache_h_last_b = h_last_b
        self.cache_h_cat = h_cat

        return scores

    def backward(self, dscores):
        """
        dscores: (N,C)
        return: dX: (N,T,D)
        """
        h_last_f = self.cache_h_last_f
        h_last_b = self.cache_h_last_b
        h_cat = self.cache_h_cat

        # 分类头梯度
        self.dWo = h_cat.T @ dscores              # (2H,C)
        self.dbo = dscores.sum(axis=0)            # (C,)

        dh_cat = dscores @ self.Wo.T              # (N,2H)
        dh_last_f = dh_cat[:, :self.hidden_dim]   # (N,H)
        dh_last_b = dh_cat[:, self.hidden_dim:]   # (N,H)

        # forward RNN 的 dh：只有最后一步非 0
        X_f, Wx_f, Wh_f, b_f, hs_f = self.cache_f
        N, T, D = X_f.shape
        dh_f = np.zeros_like(hs_f)
        dh_f[:, T-1, :] = dh_last_f

        dX_f, self.dWx_f, self.dWh_f, self.dbh_f = rnn_backward(dh_f, self.cache_f)

        # backward RNN 在反转序列上：
        X_b, Wx_b, Wh_b, b_b, hs_b = self.cache_b
        dh_b = np.zeros_like(hs_b)
        dh_b[:, T-1, :] = dh_last_b

        dX_b_rev, self.dWx_b, self.dWh_b, self.dbh_b = rnn_backward(dh_b, self.cache_b)
        # 把反转的梯度翻回来
        dX_b = dX_b_rev[:, ::-1, :]

        dX = dX_f + dX_b
        return dX

    def params_and_grads(self):
        params = [
            self.Wx_f, self.Wh_f, self.bh_f,
            self.Wx_b, self.Wh_b, self.bh_b,
            self.Wo, self.bo,
        ]
        grads = [
            self.dWx_f, self.dWh_f, self.dbh_f,
            self.dWx_b, self.dWh_b, self.dbh_b,
            self.dWo, self.dbo,
        ]
        return params, grads


# ============================================================
# RNN 序列标注模型
# ============================================================
class RNNTaggerNP:
    """
    RNN 序列标注模型:
      对每个时间步的 hidden 做线性分类。
    """

    def __init__(self, input_dim, hidden_dim, num_tags, weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_tags = num_tags

        D, H, C = input_dim, hidden_dim, num_tags

        self.Wx = np.random.randn(D, H) * weight_scale
        self.Wh = np.random.randn(H, H) * weight_scale
        self.bh = np.zeros(H, dtype=np.float32)

        self.Wo = np.random.randn(H, C) * weight_scale
        self.bo = np.zeros(C, dtype=np.float32)

        self.dWx = np.zeros_like(self.Wx)
        self.dWh = np.zeros_like(self.Wh)
        self.dbh = np.zeros_like(self.bh)
        self.dWo = np.zeros_like(self.Wo)
        self.dbo = np.zeros_like(self.bo)

        self.cache_rnn = None
        self.cache_hs = None
        self.cache_scores = None

    def forward(self, X):
        """
        X: (N,T,D)
        return: scores: (N,T,C)
        """
        hs, h_last, cache = rnn_forward(X, self.Wx, self.Wh, self.bh)
        scores = hs @ self.Wo + self.bo            # (N,T,H) @ (H,C) = (N,T,C)

        self.cache_rnn = cache
        self.cache_hs = hs
        self.cache_scores = scores
        return scores

    def backward(self, dscores):
        """
        dscores: (N,T,C) = dL/dscores
        return: dX: (N,T,D)
        """
        hs = self.cache_hs
        N, T, H = hs.shape
        C = dscores.shape[-1]

        # 线性层梯度
        # 把 (N,T,H) 和 (N,T,C) 展平到 (N*T, H/C)
        hs_flat = hs.reshape(-1, H)
        ds_flat = dscores.reshape(-1, C)

        self.dWo = hs_flat.T @ ds_flat             # (H,C)
        self.dbo = ds_flat.sum(axis=0)             # (C,)

        dh_flat = ds_flat @ self.Wo.T              # (N*T,H)
        dh = dh_flat.reshape(N, T, H)              # (N,T,H)

        dX, self.dWx, self.dWh, self.dbh = rnn_backward(dh, self.cache_rnn)
        return dX

    def params_and_grads(self):
        params = [self.Wx, self.Wh, self.bh, self.Wo, self.bo]
        grads  = [self.dWx, self.dWh, self.dbh, self.dWo, self.dbo]
        return params, grads

# ============================================================
# 额外工具：带 dh0 的 RNN 反向传播（用于 seq2seq）
# ============================================================
def rnn_backward_with_dh0(dh, cache):
    """
    和 rnn_backward 基本一样，但额外返回对初始 hidden h0 的梯度 dh0。

    dh: (N, T, H)  对每个时间步 hidden 的梯度
    cache: rnn_forward 返回的 cache

    返回:
      dX:  (N, T, D)
      dWx: (D, H)
      dWh: (H, H)
      db:  (H,)
      dh0: (N, H)    对初始 hidden 的梯度
    """
    X, Wx, Wh, b, hs = cache
    N, T, D = X.shape
    H = Wh.shape[0]

    dX = np.zeros_like(X)
    dWx = np.zeros_like(Wx)
    dWh = np.zeros_like(Wh)
    db  = np.zeros_like(b)

    dh_next = np.zeros((N, H), dtype=np.float32)

    for t in reversed(range(T)):
        h_t = hs[:, t, :]                         # (N,H)
        h_prev = np.zeros_like(h_t) if t == 0 else hs[:, t-1, :]
        x_t = X[:, t, :]

        dh_total = dh[:, t, :] + dh_next         # (N,H)
        dtanh = dh_total * (1.0 - h_t ** 2)      # (N,H)

        dWx += x_t.T @ dtanh                     # (D,H)
        dWh += h_prev.T @ dtanh                  # (H,H)
        db  += dtanh.sum(axis=0)                 # (H,)

        dX[:, t, :] = dtanh @ Wx.T               # (N,D)
        dh_next = dtanh @ Wh.T                   # (N,H)

    dh0 = dh_next
    return dX, dWx, dWh, db, dh0


# ============================================================
# Seq2Seq（无注意力）：RNNSeq2SeqNP
# ============================================================
class RNNSeq2SeqNP:
    """
    RNN Encoder-Decoder（无注意力）numpy 版本。

    假设：
      - 源序列 X_src: (N, T_src, D_src)
      - 目标输入 X_tgt_in: (N, T_tgt, D_tgt)  (teacher forcing, 一般是 <bos> + y[:-1])
      - 输出 scores: (N, T_tgt, V)  每个时间步预测下一个 token

    参数：
      Encoder:
        Wx_enc: (D_src, H)
        Wh_enc: (H, H)
        b_enc:  (H,)
      Decoder:
        Wx_dec: (D_tgt, H)
        Wh_dec: (H, H)
        b_dec:  (H,)
      Output:
        Wo:     (H, V)
        bo:     (V,)
    """

    def __init__(self, input_dim_src, input_dim_tgt, hidden_dim, vocab_size,
                 weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self.input_dim_src = input_dim_src
        self.input_dim_tgt = input_dim_tgt
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size

        D_src, D_tgt, H, V = input_dim_src, input_dim_tgt, hidden_dim, vocab_size

        # Encoder RNN 参数
        self.Wx_enc = np.random.randn(D_src, H) * weight_scale
        self.Wh_enc = np.random.randn(H, H) * weight_scale
        self.b_enc  = np.zeros(H, dtype=np.float32)

        # Decoder RNN 参数
        self.Wx_dec = np.random.randn(D_tgt, H) * weight_scale
        self.Wh_dec = np.random.randn(H, H) * weight_scale
        self.b_dec  = np.zeros(H, dtype=np.float32)

        # 输出层参数
        self.Wo = np.random.randn(H, V) * weight_scale
        self.bo = np.zeros(V, dtype=np.float32)

        # 梯度
        self.dWx_enc = np.zeros_like(self.Wx_enc)
        self.dWh_enc = np.zeros_like(self.Wh_enc)
        self.db_enc  = np.zeros_like(self.b_enc)

        self.dWx_dec = np.zeros_like(self.Wx_dec)
        self.dWh_dec = np.zeros_like(self.Wh_dec)
        self.db_dec  = np.zeros_like(self.b_dec)

        self.dWo = np.zeros_like(self.Wo)
        self.dbo = np.zeros_like(self.bo)

        # 缓存
        self.cache_enc = None
        self.cache_dec = None
        self.cache_h_last_enc = None
        self.cache_hs_dec = None
        self.cache_scores = None

    def forward(self, X_src, X_tgt_in):
        """
        X_src:   (N, T_src, D_src)
        X_tgt_in:(N, T_tgt, D_tgt)
        return:
          scores: (N, T_tgt, V)
        """
        # ----- Encoder -----
        hs_enc, h_last_enc, cache_enc = rnn_forward(
            X_src, self.Wx_enc, self.Wh_enc, self.b_enc
        )

        # ----- Decoder -----
        hs_dec, h_last_dec, cache_dec = rnn_forward(
            X_tgt_in, self.Wx_dec, self.Wh_dec, self.b_dec, h0=h_last_enc
        )  # hs_dec: (N,T_tgt,H)

        scores = hs_dec @ self.Wo + self.bo  # (N,T_tgt,H) @ (H,V) = (N,T_tgt,V)

        # 缓存
        self.cache_enc = cache_enc
        self.cache_dec = cache_dec
        self.cache_h_last_enc = h_last_enc
        self.cache_hs_dec = hs_dec
        self.cache_scores = scores

        return scores

    def backward(self, dscores):
        """
        dscores: (N, T_tgt, V) = dL/dscores

        返回:
          dX_src:   (N, T_src, D_src)
          dX_tgt_in:(N, T_tgt, D_tgt)
        """
        hs_dec = self.cache_hs_dec
        N, T_tgt, H = hs_dec.shape
        V = dscores.shape[-1]

        # ----- 输出层梯度 -----
        hs_flat = hs_dec.reshape(-1, H)         # (N*T_tgt, H)
        ds_flat = dscores.reshape(-1, V)        # (N*T_tgt, V)

        self.dWo = hs_flat.T @ ds_flat          # (H,V)
        self.dbo = ds_flat.sum(axis=0)          # (V,)

        dh_flat = ds_flat @ self.Wo.T           # (N*T_tgt, H)
        dh_dec = dh_flat.reshape(N, T_tgt, H)   # (N,T_tgt,H)

        # ----- Decoder RNN 反向，得到对 decoder 初始 hidden 的梯度 dh0_dec -----
        dX_tgt_in, self.dWx_dec, self.dWh_dec, self.db_dec, dh0_dec = \
            rnn_backward_with_dh0(dh_dec, self.cache_dec)  # dh0_dec: (N,H)

        # ----- Encoder 反向 -----
        # encoder 的 hidden 在本模型中只通过:
        #   1) 最后一步 hidden h_last_enc （作为 decoder 的 h0）
        # 所以构造 dh_enc: 只有最后时间步有额外 dh0_dec
        X_enc, Wx_enc, Wh_enc, b_enc, hs_enc = self.cache_enc
        N, T_src, D_src = X_enc.shape

        dh_enc = np.zeros_like(hs_enc)          # (N,T_src,H)
        dh_enc[:, T_src - 1, :] += dh0_dec      # 叠加到最后时间步

        dX_src, self.dWx_enc, self.dWh_enc, self.db_enc = \
            rnn_backward(dh_enc, self.cache_enc)

        return dX_src, dX_tgt_in

    def params_and_grads(self):
        params = [
            self.Wx_enc, self.Wh_enc, self.b_enc,
            self.Wx_dec, self.Wh_dec, self.b_dec,
            self.Wo, self.bo,
        ]
        grads = [
            self.dWx_enc, self.dWh_enc, self.db_enc,
            self.dWx_dec, self.dWh_dec, self.db_dec,
            self.dWo, self.dbo,
        ]
        return params, grads


# ============================================================
# 工具：softmax & DotAttentionNP
# ============================================================
def softmax_np(x, axis=-1):
    """
    数值稳定版 softmax
    """
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shift)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


class DotAttentionNP:
    """
    Luong dot 注意力 (numpy 版)：

      score_t,s = h_t^{dec} · h_s^{enc}
      α_t = softmax(score_t)
      context_t = Σ_s α_t,s * h_s^{enc}

    输入:
      dec_h_t:   (N, H)           当前 decoder hidden
      enc_h_all:(N, T_src, H)     encoder 所有时间步 hidden
    """

    def __init__(self):
        pass

    def forward(self, dec_h_t, enc_h_all):
        """
        dec_h_t:   (N,H)
        enc_h_all:(N,T_src,H)

        返回:
          context_t:    (N,H)
          attn_weights: (N,T_src)
          scores:       (N,T_src)  未归一化，对反向有用
        """
        # scores[n,s] = dot(enc_h_all[n,s], dec_h_t[n])
        # 利用广播: (N,T,H) * (N,1,H) -> sum over H
        scores = np.sum(enc_h_all * dec_h_t[:, None, :], axis=2)   # (N,T_src)
        attn_weights = softmax_np(scores, axis=1)                  # (N,T_src)
        # context = Σ_s α_s * h_s
        context = np.sum(attn_weights[:, :, None] * enc_h_all, axis=1)  # (N,H)
        return context, attn_weights, scores


# ============================================================
# Seq2Seq + Attention：RNNSeq2SeqAttnNP
# ============================================================
class RNNSeq2SeqAttnNP:
    """
    RNN Encoder-Decoder + Luong dot Attention (numpy 版)

    输入:
      X_src:    (N,T_src,D_src)
      X_tgt_in: (N,T_tgt,D_tgt)

    输出:
      scores:   (N,T_tgt,V)

    计算流程：
      1. Encoder: X_src -> hs_enc (N,T_src,H), h_last_enc (N,H)
      2. Decoder RNN：X_tgt_in 以 h_last_enc 为 h0 得到 hs_dec (N,T_tgt,H)
      3. 对每个 decoder 时间步 t:
         - 计算注意力 α_t over encoder hidden
         - context_t = Σ_s α_t,s * h_s^{enc}
         - concat_t = [h_t^{dec}; context_t]
         - fused_t  = tanh(concat_t Wc + bc)
         - score_t  = fused_t Wo + bo
    """

    def __init__(self, input_dim_src, input_dim_tgt, hidden_dim, vocab_size,
                 weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self.input_dim_src = input_dim_src
        self.input_dim_tgt = input_dim_tgt
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size

        D_src, D_tgt, H, V = input_dim_src, input_dim_tgt, hidden_dim, vocab_size

        # Encoder RNN 参数
        self.Wx_enc = np.random.randn(D_src, H) * weight_scale
        self.Wh_enc = np.random.randn(H, H) * weight_scale
        self.b_enc  = np.zeros(H, dtype=np.float32)

        # Decoder RNN 参数
        self.Wx_dec = np.random.randn(D_tgt, H) * weight_scale
        self.Wh_dec = np.random.randn(H, H) * weight_scale
        self.b_dec  = np.zeros(H, dtype=np.float32)

        # 注意力 & 融合 & 输出层参数
        self.attn = DotAttentionNP()
        self.Wc = np.random.randn(2 * H, H) * weight_scale   # [h_t; context_t] -> H
        self.bc = np.zeros(H, dtype=np.float32)
        self.Wo = np.random.randn(H, V) * weight_scale
        self.bo = np.zeros(V, dtype=np.float32)

        # 梯度
        self.dWx_enc = np.zeros_like(self.Wx_enc)
        self.dWh_enc = np.zeros_like(self.Wh_enc)
        self.db_enc  = np.zeros_like(self.b_enc)

        self.dWx_dec = np.zeros_like(self.Wx_dec)
        self.dWh_dec = np.zeros_like(self.Wh_dec)
        self.db_dec  = np.zeros_like(self.b_dec)

        self.dWc = np.zeros_like(self.Wc)
        self.dbc = np.zeros_like(self.bc)
        self.dWo = np.zeros_like(self.Wo)
        self.dbo = np.zeros_like(self.bo)

        # 缓存
        self.cache_enc = None
        self.cache_dec = None
        self.cache_hs_enc = None
        self.cache_hs_dec = None
        self.cache_contexts = None
        self.cache_attn = None      # (N,T_tgt,T_src)
        self.cache_scores_attn = None
        self.cache_fused = None     # (N,T_tgt,H)
        self.cache_concat = None    # (N,T_tgt,2H)
        self.cache_scores = None

    def forward(self, X_src, X_tgt_in):
        """
        X_src:    (N,T_src,D_src)
        X_tgt_in: (N,T_tgt,D_tgt)

        return:
          scores: (N,T_tgt,V)
        """
        # ----- Encoder -----
        hs_enc, h_last_enc, cache_enc = rnn_forward(
            X_src, self.Wx_enc, self.Wh_enc, self.b_enc
        )  # (N,T_src,H)

        # ----- Decoder RNN -----
        hs_dec, h_last_dec, cache_dec = rnn_forward(
            X_tgt_in, self.Wx_dec, self.Wh_dec, self.b_dec, h0=h_last_enc
        )  # (N,T_tgt,H)

        N, T_tgt, H = hs_dec.shape
        _, T_src, _ = hs_enc.shape

        contexts = np.zeros((N, T_tgt, H), dtype=np.float32)
        attn_all = np.zeros((N, T_tgt, T_src), dtype=np.float32)
        scores_attn_all = np.zeros((N, T_tgt, T_src), dtype=np.float32)
        fused = np.zeros((N, T_tgt, H), dtype=np.float32)
        concat = np.zeros((N, T_tgt, 2 * H), dtype=np.float32)
        scores = np.zeros((N, T_tgt, self.vocab_size), dtype=np.float32)

        # 对每个时间步 t 做注意力 + 输出
        for t in range(T_tgt):
            dec_h_t = hs_dec[:, t, :]  # (N,H)
            context_t, attn_t, scores_t = self.attn.forward(dec_h_t, hs_enc)
            contexts[:, t, :] = context_t
            attn_all[:, t, :] = attn_t
            scores_attn_all[:, t, :] = scores_t

            concat_t = np.concatenate([dec_h_t, context_t], axis=1)  # (N,2H)
            concat[:, t, :] = concat_t

            z_t = concat_t @ self.Wc + self.bc          # (N,H)
            fused_t = np.tanh(z_t)                     # (N,H)
            fused[:, t, :] = fused_t

            scores_t_out = fused_t @ self.Wo + self.bo # (N,V)
            scores[:, t, :] = scores_t_out

        # 缓存
        self.cache_enc = cache_enc
        self.cache_dec = cache_dec
        self.cache_hs_enc = hs_enc
        self.cache_hs_dec = hs_dec
        self.cache_contexts = contexts
        self.cache_attn = attn_all
        self.cache_scores_attn = scores_attn_all
        self.cache_fused = fused
        self.cache_concat = concat
        self.cache_scores = scores

        return scores

    def backward(self, dscores):
        """
        dscores: (N,T_tgt,V) = dL/dscores

        返回:
          dX_src:    (N,T_src,D_src)
          dX_tgt_in: (N,T_tgt,D_tgt)
        """
        hs_enc = self.cache_hs_enc      # (N,T_src,H)
        hs_dec = self.cache_hs_dec      # (N,T_tgt,H)
        contexts = self.cache_contexts  # (N,T_tgt,H)
        attn = self.cache_attn          # (N,T_tgt,T_src)
        fused = self.cache_fused        # (N,T_tgt,H)
        concat = self.cache_concat      # (N,T_tgt,2H)

        N, T_tgt, H = hs_dec.shape
        _, T_src, _ = hs_enc.shape
        V = dscores.shape[-1]

        # ---------- 1. 输出层 Wo, bo ----------
        fused_flat = fused.reshape(-1, H)     # (N*T_tgt,H)
        ds_flat = dscores.reshape(-1, V)      # (N*T_tgt,V)

        self.dWo = fused_flat.T @ ds_flat     # (H,V)
        self.dbo = ds_flat.sum(axis=0)        # (V,)

        dfused_flat = ds_flat @ self.Wo.T     # (N*T_tgt,H)
        dfused = dfused_flat.reshape(N, T_tgt, H)  # (N,T_tgt,H)

        # ---------- 2. fused = tanh(z), z = concat @ Wc + bc ----------
        # dz = dfused * (1 - fused^2)
        dz = dfused * (1.0 - fused ** 2)      # (N,T_tgt,H)

        # Wc, bc 梯度
        concat_flat = concat.reshape(-1, 2 * H)   # (N*T_tgt,2H)
        dz_flat = dz.reshape(-1, H)               # (N*T_tgt,H)

        self.dWc = concat_flat.T @ dz_flat        # (2H,H)
        self.dbc = dz_flat.sum(axis=0)            # (H,)

        # dconcat
        dconcat_flat = dz_flat @ self.Wc.T        # (N*T_tgt,2H)
        dconcat = dconcat_flat.reshape(N, T_tgt, 2 * H)  # (N,T_tgt,2H)

        ddec_from_concat = dconcat[:, :, :H]      # (N,T_tgt,H)
        dcontext = dconcat[:, :, H:]              # (N,T_tgt,H)

        # ---------- 3. context_t = Σ_s α_t,s * h_s^{enc} ----------
        # 对 context 的梯度传给 alpha 和 hs_enc
        # d_alpha: (N,T_tgt,T_src)
        d_alpha = np.sum(
            dcontext[:, :, None, :] * hs_enc[:, None, :, :], axis=3
        )  # (N,T_tgt,T_src)

        # 来自 context 的 hs_enc 梯度
        d_hs_from_ctx = np.sum(
            attn[:, :, :, None] * dcontext[:, :, None, :],
            axis=1
        )  # (N,T_src,H)

        # ---------- 4. softmax: α = softmax(scores_attn) ----------
        # 对 scores_attn 的梯度: ds_scores_attn
        alpha = attn                                      # (N,T_tgt,T_src)
        # sum_j d_alpha_j * alpha_j
        tmp = np.sum(d_alpha * alpha, axis=2, keepdims=True)   # (N,T_tgt,1)
        ds_scores_attn = alpha * (d_alpha - tmp)               # (N,T_tgt,T_src)

        # ---------- 5. scores_attn_t,s = dot(hs_enc_s, hs_dec_t) ----------
        # dec hidden 的梯度来自 attention scores：
        # d_dec_from_scores[n,t,h] = Σ_s ds_scores_attn[n,t,s] * hs_enc[n,s,h]
        d_dec_from_scores = np.sum(
            ds_scores_attn[:, :, :, None] * hs_enc[:, None, :, :],
            axis=2
        )  # (N,T_tgt,H)

        # hs_enc 的梯度来自 attention scores：
        # d_hs_from_scores[n,s,h] = Σ_t ds_scores_attn[n,t,s] * hs_dec[n,t,h]
        d_hs_from_scores = np.sum(
            ds_scores_attn[:, :, :, None] * hs_dec[:, :, None, :],
            axis=1
        )  # (N,T_src,H)

        # ---------- 6. 汇总 decoder hidden 的梯度 ----------
        dh_dec = ddec_from_concat + d_dec_from_scores   # (N,T_tgt,H)

        # ---------- 7. Decoder RNN 反向，得到 dh0_dec ----------
        dX_tgt_in, self.dWx_dec, self.dWh_dec, self.db_dec, dh0_dec = \
            rnn_backward_with_dh0(dh_dec, self.cache_dec)    # dh0_dec:(N,H)

        # ---------- 8. Encoder hidden 的总梯度 ----------
        # 来自 context + 来自 scores_attn
        dhs_enc_total = d_hs_from_ctx + d_hs_from_scores     # (N,T_src,H)

        # 最后一个时间步的 hidden 又是 decoder 的 h0
        # 所以在 t = T_src-1 上再加 dh0_dec
        dhs_enc_total[:, -1, :] += dh0_dec

        # ---------- 9. Encoder RNN 反向 ----------
        dX_src, self.dWx_enc, self.dWh_enc, self.db_enc = \
            rnn_backward(dhs_enc_total, self.cache_enc)

        return dX_src, dX_tgt_in

    def params_and_grads(self):
        params = [
            self.Wx_enc, self.Wh_enc, self.b_enc,
            self.Wx_dec, self.Wh_dec, self.b_dec,
            self.Wc, self.bc,
            self.Wo, self.bo,
        ]
        grads = [
            self.dWx_enc, self.dWh_enc, self.db_enc,
            self.dWx_dec, self.dWh_dec, self.db_dec,
            self.dWc, self.dbc,
            self.dWo, self.dbo,
        ]
        return params, grads


# ============================================================
# 训练 demo：用 SimpleRNNClassifierNP 在 toy 数据上跑几步
# ============================================================
def demo_rnn_classifier():
    np.random.seed(0)

    # toy 数据
    N, T, D, H, C = 128, 10, 5, 16, 3
    X = np.random.randn(N, T, D).astype(np.float32)

    # 人为构造标签：看最后一个时间步的和，分成 3 类
    s = X[:, -1, :].sum(axis=1)
    y = np.zeros(N, dtype=np.int64)
    y[s > 0.5] = 1
    y[s > 1.0] = 2

    model = RNNClassifierNP(input_dim=D, hidden_dim=H, num_classes=C, seed=42)
    # 或者：model = BiRNNClassifierNP(input_dim=D, hidden_dim=H, num_classes=C, seed=42)
    optim = SGD(lr=0.1)

    for epoch in range(20):
        # 前向
        scores = model.forward(X)             # (N,C)
        loss, probs = cross_entropy_loss(scores, y)

        # 反向
        dscores = cross_entropy_grad(scores, y)  # (N,C)
        model.backward(dscores)
        params, grads = model.params_and_grads()
        optim.step(params, grads)

        # 计算准确率
        preds = np.argmax(scores, axis=1)
        acc = (preds == y).mean()
        print(f"[RNN cls] Epoch {epoch+1:02d}: loss={loss:.4f}, acc={acc:.3f}")


# ============================================================
# 训练 demo2：Seq2Seq（无注意力）复制任务
# ============================================================

def demo_seq2seq_no_attention():
    np.random.seed(1)

    # toy 超参数
    N = 64           # batch size
    T_src = 5        # 源序列长度
    T_tgt = 5        # 目标序列长度（这里设置成一样）
    V = 10           # 词表大小（0..9）

    hidden_dim = 32
    input_dim_src = V    # 用 one-hot，所以输入维度 = 词表大小
    input_dim_tgt = V
    vocab_size = V

    # 构造 toy 数据：复制任务
    # src_tokens: (N, T_src)，取值 1..V-1，0 留着当 BOS 用
    src_tokens = np.random.randint(1, V, size=(N, T_src), dtype=np.int64)
    # 目标序列就等于源序列（copy）
    tgt_tokens = src_tokens.copy()         # (N, T_tgt)

    bos_id = 0
    # decoder 输入 = [BOS, y_0, ..., y_{T-2}]
    tgt_in_tokens = np.zeros((N, T_tgt), dtype=np.int64)
    tgt_in_tokens[:, 0] = bos_id
    tgt_in_tokens[:, 1:] = tgt_tokens[:, :-1]

    # one-hot 编码
    eye = np.eye(V, dtype=np.float32)
    X_src = eye[src_tokens]       # (N,T_src,V)
    X_tgt_in = eye[tgt_in_tokens] # (N,T_tgt,V)
    y_tgt = tgt_tokens            # (N,T_tgt)

    # 模型 & 优化器
    model = RNNSeq2SeqNP(
        input_dim_src=input_dim_src,
        input_dim_tgt=input_dim_tgt,
        hidden_dim=hidden_dim,
        vocab_size=vocab_size,
        weight_scale=0.01,
        seed=123,
    )
    optim = SGD(lr=0.5)

    num_epochs = 30
    for epoch in range(1, num_epochs + 1):
        # 前向
        scores = model.forward(X_src, X_tgt_in)    # (N,T_tgt,V)

        # 展平做交叉熵: (N*T_tgt, V) & (N*T_tgt,)
        N_batch, T, Vv = scores.shape
        scores_flat = scores.reshape(-1, Vv)
        y_flat = y_tgt.reshape(-1)

        loss, probs = cross_entropy_loss(scores_flat, y_flat)
        dscores_flat = cross_entropy_grad(scores_flat, y_flat)
        dscores = dscores_flat.reshape(N_batch, T, Vv)

        # 反向
        dX_src, dX_tgt_in = model.backward(dscores)
        params, grads = model.params_and_grads()
        optim.step(params, grads)

        # 计算 token 级别准确率
        preds_flat = np.argmax(scores_flat, axis=1)
        acc = (preds_flat == y_flat).mean()

        print(f"[Seq2Seq no-attn] Epoch {epoch:02d}: loss={loss:.4f}, acc={acc:.3f}")
        

# ============================================================
# 训练 demo3：Seq2Seq + Attention 复制任务
# ============================================================

def demo_seq2seq_with_attention():
    np.random.seed(2)

    # toy 超参数
    N = 64
    T_src = 5
    T_tgt = 5
    V = 10

    hidden_dim = 32
    input_dim_src = V
    input_dim_tgt = V
    vocab_size = V

    # 同样的复制任务
    src_tokens = np.random.randint(1, V, size=(N, T_src), dtype=np.int64)
    tgt_tokens = src_tokens.copy()

    bos_id = 0
    tgt_in_tokens = np.zeros((N, T_tgt), dtype=np.int64)
    tgt_in_tokens[:, 0] = bos_id
    tgt_in_tokens[:, 1:] = tgt_tokens[:, :-1]

    eye = np.eye(V, dtype=np.float32)
    X_src = eye[src_tokens]       # (N,T_src,V)
    X_tgt_in = eye[tgt_in_tokens] # (N,T_tgt,V)
    y_tgt = tgt_tokens            # (N,T_tgt)

    model = RNNSeq2SeqAttnNP(
        input_dim_src=input_dim_src,
        input_dim_tgt=input_dim_tgt,
        hidden_dim=hidden_dim,
        vocab_size=vocab_size,
        weight_scale=0.01,
        seed=456,
    )
    optim = SGD(lr=0.5)

    num_epochs = 30
    for epoch in range(1, num_epochs + 1):
        scores = model.forward(X_src, X_tgt_in)     # (N,T_tgt,V)

        N_batch, T, Vv = scores.shape
        scores_flat = scores.reshape(-1, Vv)
        y_flat = y_tgt.reshape(-1)

        loss, probs = cross_entropy_loss(scores_flat, y_flat)
        dscores_flat = cross_entropy_grad(scores_flat, y_flat)
        dscores = dscores_flat.reshape(N_batch, T, Vv)

        dX_src, dX_tgt_in = model.backward(dscores)
        params, grads = model.params_and_grads()
        optim.step(params, grads)

        preds_flat = np.argmax(scores_flat, axis=1)
        acc = (preds_flat == y_flat).mean()

        print(f"[Seq2Seq + attn] Epoch {epoch:02d}: loss={loss:.4f}, acc={acc:.3f}")
        

# ============================================================
# 训练 demo：用 SimpleRNNClassifierNP 在 toy 数据上跑几步
# ============================================================
if __name__ == "__main__":
    np.random.seed(0)

    # 分类 demo
    demo_rnn_classifier()
    
    # 新增：Seq2Seq 无注意力 demo
    demo_seq2seq_no_attention()

    # 新增：Seq2Seq + 注意力 demo
    demo_seq2seq_with_attention()
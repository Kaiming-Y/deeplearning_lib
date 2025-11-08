import numpy as np
from Optimizers.sgd import SGD
from Losses.classification.cross_entropy_loss import cross_entropy_loss, cross_entropy_grad, cross_entropy_loss_time, cross_entropy_grad_time
from Utils.math_utils import logsumexp

# ================================
# 核心：单层 LSTM 前向 / 反向 (np)
# ================================
def lstm_forward(X, Wx, Wh, b, h0=None, c0=None):
    """
    单层 LSTM 前向 (批量 + 序列)：

    X : (N, T, D)
    Wx: (D, 4H)
    Wh: (H, 4H)
    b : (4H,)
    h0: (N, H) 或 None (默认 0)
    c0: (N, H) 或 None (默认 0)

    返回:
      hs   : (N, T, H) 所有时间步 hidden
      cs   : (N, T, H) 所有时间步 cell
      cache: 反向用到的中间量
    """
    N, T, D = X.shape
    H = Wh.shape[0]

    hs = np.zeros((N, T, H), dtype=np.float32)
    cs = np.zeros((N, T, H), dtype=np.float32)

    i_s = np.zeros((N, T, H), dtype=np.float32)
    f_s = np.zeros((N, T, H), dtype=np.float32)
    g_s = np.zeros((N, T, H), dtype=np.float32)
    o_s = np.zeros((N, T, H), dtype=np.float32)

    if h0 is None:
        h_prev = np.zeros((N, H), dtype=np.float32)
    else:
        h_prev = h0

    if c0 is None:
        c_prev = np.zeros((N, H), dtype=np.float32)
    else:
        c_prev = c0

    for t in range(T):
        x_t = X[:, t, :]  # (N,D)

        z = x_t @ Wx + h_prev @ Wh + b  # (N,4H)
        i, f, g, o = np.split(z, 4, axis=1)

        i = 1.0 / (1.0 + np.exp(-i))
        f = 1.0 / (1.0 + np.exp(-f))
        g = np.tanh(g)
        o = 1.0 / (1.0 + np.exp(-o))

        c_t = f * c_prev + i * g
        h_t = o * np.tanh(c_t)

        hs[:, t, :] = h_t
        cs[:, t, :] = c_t
        i_s[:, t, :] = i
        f_s[:, t, :] = f
        g_s[:, t, :] = g
        o_s[:, t, :] = o

        h_prev = h_t
        c_prev = c_t

    cache = (X, Wx, Wh, b, hs, cs, i_s, f_s, g_s, o_s)
    return hs, cs, cache


def lstm_backward(dh, cache, dh_last=None, dc_last=None):
    """
    LSTM BPTT：

    dh: (N, T, H)
        对每个时间步 hidden 的梯度 dL/dh_t（可能有的时间步是 0）

    dh_last: (N,H) 或 None
        对最后时间步 h_T 的额外梯度（可选）

    dc_last: (N,H) 或 None
        对最后时间步 c_T 的额外梯度（可选）

    cache: lstm_forward 返回的 cache

    返回:
      dX:  (N,T,D)
      dWx: (D,4H)
      dWh: (H,4H)
      db:  (4H,)
      dh0: (N,H)
      dc0: (N,H)
    """
    X, Wx, Wh, b, hs, cs, i_s, f_s, g_s, o_s = cache
    N, T, D = X.shape
    H = Wh.shape[0]

    dX = np.zeros_like(X)
    dWx = np.zeros_like(Wx)
    dWh = np.zeros_like(Wh)
    db = np.zeros_like(b)

    dh_next = np.zeros((N, H), dtype=np.float32)
    dc_next = np.zeros((N, H), dtype=np.float32)

    if dh_last is not None:
        dh[:, -1, :] += dh_last
    if dc_last is not None:
        dc_next += dc_last

    for t in reversed(range(T)):
        h_t = hs[:, t, :]           # (N,H)
        c_t = cs[:, t, :]
        c_prev = np.zeros_like(c_t) if t == 0 else cs[:, t - 1, :]
        h_prev = np.zeros_like(h_t) if t == 0 else hs[:, t - 1, :]

        i = i_s[:, t, :]
        f = f_s[:, t, :]
        g = g_s[:, t, :]
        o = o_s[:, t, :]

        dh_total = dh[:, t, :] + dh_next  # (N,H)

        tanh_c = np.tanh(c_t)
        do = dh_total * tanh_c
        dc = dh_total * o * (1.0 - tanh_c ** 2) + dc_next

        df = dc * c_prev
        di = dc * g
        dg = dc * i

        di_in = di * i * (1.0 - i)
        df_in = df * f * (1.0 - f)
        do_in = do * o * (1.0 - o)
        dg_in = dg * (1.0 - g ** 2)

        dz = np.concatenate([di_in, df_in, dg_in, do_in], axis=1)  # (N,4H)

        x_t = X[:, t, :]  # (N,D)
        dWx += x_t.T @ dz
        dWh += h_prev.T @ dz
        db += dz.sum(axis=0)

        dX[:, t, :] = dz @ Wx.T
        dh_next = dz @ Wh.T
        dc_next = dc * f

    dh0 = dh_next
    dc0 = dc_next
    return dX, dWx, dWh, db, dh0, dc0


# ================================
# LSTM 分类器（单向）
# ================================
class LSTMClassifierNP:
    """
    单向 LSTM 分类器：
      i,f,g,o 门实现和上面 lstm_forward 一致，
      用最后时间步 h_T 做分类：scores = h_T @ Wo + bo
    """

    def __init__(self, input_dim, hidden_dim, num_classes,
                 weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        D, H, C = input_dim, hidden_dim, num_classes

        # LSTM 参数
        self.Wx = np.random.randn(D, 4 * H) * weight_scale
        self.Wh = np.random.randn(H, 4 * H) * weight_scale
        self.b = np.zeros(4 * H, dtype=np.float32)

        # 分类头
        self.Wo = np.random.randn(H, C) * weight_scale
        self.bo = np.zeros(C, dtype=np.float32)

        # 梯度缓存
        self.dWx = np.zeros_like(self.Wx)
        self.dWh = np.zeros_like(self.Wh)
        self.db = np.zeros_like(self.b)
        self.dWo = np.zeros_like(self.Wo)
        self.dbo = np.zeros_like(self.bo)

        # 前向缓存
        self.cache_lstm = None
        self.cache_hs = None
        self.cache_scores = None

    def forward(self, X):
        """
        X: (N,T,D)
        return: scores: (N,C)
        """
        hs, cs, cache = lstm_forward(X, self.Wx, self.Wh, self.b)
        h_last = hs[:, -1, :]                  # (N,H)
        scores = h_last @ self.Wo + self.bo    # (N,C)

        self.cache_lstm = cache
        self.cache_hs = hs
        self.cache_scores = scores
        return scores

    def backward(self, dscores):
        """
        dscores: (N,C) = dL/dscores
        返回: dX: (N,T,D)
        """
        hs = self.cache_hs
        h_last = hs[:, -1, :]
        N, T, H = hs.shape

        # 分类头梯度
        self.dWo = h_last.T @ dscores               # (H,C)
        self.dbo = dscores.sum(axis=0)              # (C,)

        dh_last = dscores @ self.Wo.T               # (N,H)

        # 构造 dh: (N,T,H)，只有最后一步非 0
        dh = np.zeros_like(hs)
        dh[:, T - 1, :] = dh_last

        dX, self.dWx, self.dWh, self.db, dh0, dc0 = lstm_backward(dh, self.cache_lstm)
        return dX

    def params_and_grads(self):
        params = [self.Wx, self.Wh, self.b, self.Wo, self.bo]
        grads  = [self.dWx, self.dWh, self.db, self.dWo, self.dbo]
        return params, grads


# ================================
# BiLSTM 分类器
# ================================
class BiLSTMClassifierNP:
    """
    双向 LSTM 分类器：

    forward LSTM 在原序列上跑
    backward LSTM 在反序列 X[:, ::-1, :] 上跑
    用两个方向最后一步 hidden 拼接做分类。
    """

    def __init__(self, input_dim, hidden_dim, num_classes,
                 weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        D, H, C = input_dim, hidden_dim, num_classes

        # forward 方向 LSTM 参数
        self.Wx_f = np.random.randn(D, 4 * H) * weight_scale
        self.Wh_f = np.random.randn(H, 4 * H) * weight_scale
        self.b_f = np.zeros(4 * H, dtype=np.float32)

        # backward 方向 LSTM 参数（在反向序列上跑）
        self.Wx_b = np.random.randn(D, 4 * H) * weight_scale
        self.Wh_b = np.random.randn(H, 4 * H) * weight_scale
        self.b_b = np.zeros(4 * H, dtype=np.float32)

        # 分类头，输入维 2H
        self.Wo = np.random.randn(2 * H, C) * weight_scale
        self.bo = np.zeros(C, dtype=np.float32)

        # 梯度
        self.dWx_f = np.zeros_like(self.Wx_f)
        self.dWh_f = np.zeros_like(self.Wh_f)
        self.db_f = np.zeros_like(self.b_f)

        self.dWx_b = np.zeros_like(self.Wx_b)
        self.dWh_b = np.zeros_like(self.Wh_b)
        self.db_b = np.zeros_like(self.b_b)

        self.dWo = np.zeros_like(self.Wo)
        self.dbo = np.zeros_like(self.bo)

        # cache
        self.cache_f = None
        self.cache_b = None
        self.cache_h_last_f = None
        self.cache_h_last_b = None

    def forward(self, X):
        """
        X: (N,T,D)
        return: scores: (N,C)
        """
        N, T, D = X.shape

        # forward
        hs_f, cs_f, cache_f = lstm_forward(X, self.Wx_f, self.Wh_f, self.b_f)
        h_last_f = hs_f[:, -1, :]   # (N,H)

        # backward: 反序列
        X_rev = X[:, ::-1, :]
        hs_b_rev, cs_b_rev, cache_b = lstm_forward(X_rev, self.Wx_b, self.Wh_b, self.b_b)
        h_last_b = hs_b_rev[:, -1, :]  # (N,H)

        h_cat = np.concatenate([h_last_f, h_last_b], axis=1)  # (N,2H)
        scores = h_cat @ self.Wo + self.bo                    # (N,C)

        self.cache_f = cache_f
        self.cache_b = cache_b
        self.cache_h_last_f = h_last_f
        self.cache_h_last_b = h_last_b

        return scores

    def backward(self, dscores):
        """
        dscores: (N,C)
        return: dX: (N,T,D)
        """
        h_last_f = self.cache_h_last_f
        h_last_b = self.cache_h_last_b

        # 分类层梯度
        self.dWo = np.concatenate([h_last_f, h_last_b], axis=1).T @ dscores  # (2H,C)
        self.dbo = dscores.sum(axis=0)                                       # (C,)

        dh_cat = dscores @ self.Wo.T   # (N,2H)
        dh_last_f = dh_cat[:, :self.hidden_dim]   # (N,H)
        dh_last_b = dh_cat[:, self.hidden_dim:]   # (N,H)

        # forward LSTM 反向：构造 dh_f 只有最后一步非0
        X_f, Wx_f, Wh_f, b_f, hs_f, cs_f, i_s_f, f_s_f, g_s_f, o_s_f = self.cache_f
        N, T, D = X_f.shape
        dh_f = np.zeros_like(hs_f)  # (N,T,H)
        dh_f[:, T - 1, :] = dh_last_f

        dX_f, self.dWx_f, self.dWh_f, self.db_f, dh0_f, dc0_f = lstm_backward(dh_f, self.cache_f)

        # backward LSTM 反向：在反序列上
        X_b, Wx_b, Wh_b, b_b, hs_b, cs_b, i_s_b, f_s_b, g_s_b, o_s_b = self.cache_b
        dh_b = np.zeros_like(hs_b)
        dh_b[:, T - 1, :] = dh_last_b

        dX_b_rev, self.dWx_b, self.dWh_b, self.db_b, dh0_b, dc0_b = lstm_backward(dh_b, self.cache_b)
        # 映射回原时间顺序
        dX_b = dX_b_rev[:, ::-1, :]

        dX = dX_f + dX_b
        return dX

    def params_and_grads(self):
        params = [
            self.Wx_f, self.Wh_f, self.b_f,
            self.Wx_b, self.Wh_b, self.b_b,
            self.Wo, self.bo
        ]
        grads = [
            self.dWx_f, self.dWh_f, self.db_f,
            self.dWx_b, self.dWh_b, self.db_b,
            self.dWo, self.dbo
        ]
        return params, grads


# ================================
# LSTM 序列标注（每个时间步分类）
# ================================
class LSTMTaggerNP:
    """
    LSTM 序列标注：
      hs: (N,T,H)
      scores_t = hs_t @ Wo + bo → (N,T,C)
    """

    def __init__(self, input_dim, hidden_dim, num_tags,
                 weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_tags = num_tags

        D, H, C = input_dim, hidden_dim, num_tags

        self.Wx = np.random.randn(D, 4 * H) * weight_scale
        self.Wh = np.random.randn(H, 4 * H) * weight_scale
        self.b = np.zeros(4 * H, dtype=np.float32)

        self.Wo = np.random.randn(H, C) * weight_scale
        self.bo = np.zeros(C, dtype=np.float32)

        self.dWx = np.zeros_like(self.Wx)
        self.dWh = np.zeros_like(self.Wh)
        self.db = np.zeros_like(self.b)
        self.dWo = np.zeros_like(self.Wo)
        self.dbo = np.zeros_like(self.bo)

        self.cache_lstm = None
        self.cache_hs = None
        self.cache_scores = None

    def forward(self, X):
        """
        X: (N,T,D)
        return: scores: (N,T,C)
        """
        hs, cs, cache = lstm_forward(X, self.Wx, self.Wh, self.b)
        N, T, H = hs.shape
        C = self.num_tags

        scores = hs @ self.Wo + self.bo  # (N,T,H) @ (H,C) = (N,T,C)

        self.cache_lstm = cache
        self.cache_hs = hs
        self.cache_scores = scores
        return scores

    def backward(self, dscores):
        """
        dscores: (N,T,C)
        return: dX: (N,T,D)
        """
        hs = self.cache_hs
        N, T, H = hs.shape
        C = self.num_tags

        hs_flat = hs.reshape(-1, H)
        ds_flat = dscores.reshape(-1, C)

        self.dWo = hs_flat.T @ ds_flat          # (H,C)
        self.dbo = ds_flat.sum(axis=0)          # (C,)

        dh_flat = ds_flat @ self.Wo.T           # (N*T,H)
        dh = dh_flat.reshape(N, T, H)           # (N,T,H)

        dX, self.dWx, self.dWh, self.db, dh0, dc0 = lstm_backward(dh, self.cache_lstm)
        return dX

    def params_and_grads(self):
        params = [self.Wx, self.Wh, self.b, self.Wo, self.bo]
        grads  = [self.dWx, self.dWh, self.db, self.dWo, self.dbo]
        return params, grads


# ================================
# LSTM 语言模型 (NP)
# ================================
class LSTMLanguageModelNP:
    """
    简单 LSTM 语言模型 (np):

      - embedding: W_embed (V,E)
      - LSTM: (E → H)
      - 输出层: H → V ，对每个时间步预测下一个 token 的分布
    """

    def __init__(self, vocab_size, embed_size, hidden_dim,
                 weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.hidden_dim = hidden_dim

        V, E, H = vocab_size, embed_size, hidden_dim

        self.W_embed = np.random.randn(V, E) * weight_scale

        self.Wx = np.random.randn(E, 4 * H) * weight_scale
        self.Wh = np.random.randn(H, 4 * H) * weight_scale
        self.b = np.zeros(4 * H, dtype=np.float32)

        self.Wo = np.random.randn(H, V) * weight_scale
        self.bo = np.zeros(V, dtype=np.float32)

        self.dW_embed = np.zeros_like(self.W_embed)
        self.dWx = np.zeros_like(self.Wx)
        self.dWh = np.zeros_like(self.Wh)
        self.db = np.zeros_like(self.b)
        self.dWo = np.zeros_like(self.Wo)
        self.dbo = np.zeros_like(self.bo)

        self.cache_lstm = None
        self.cache_hs = None
        self.cache_input_ids = None

    def forward(self, input_ids):
        """
        input_ids: (N,T) int
        return: scores: (N,T,V)
        """
        N, T = input_ids.shape
        # embedding lookup
        X = self.W_embed[input_ids]    # (N,T,E)

        hs, cs, cache = lstm_forward(X, self.Wx, self.Wh, self.b)
        N, T, H = hs.shape
        V = self.vocab_size

        hs_flat = hs.reshape(-1, H)
        scores_flat = hs_flat @ self.Wo + self.bo  # (N*T,V)
        scores = scores_flat.reshape(N, T, V)

        self.cache_lstm = cache
        self.cache_hs = hs
        self.cache_input_ids = input_ids
        return scores

    def backward(self, dscores):
        """
        dscores: (N,T,V) = dL/dscores
        反向：更新 dWo,dbo, 反传到 LSTM 再反到 embedding。
        """
        input_ids = self.cache_input_ids
        hs = self.cache_hs
        N, T, H = hs.shape
        V = self.vocab_size

        hs_flat = hs.reshape(-1, H)
        ds_flat = dscores.reshape(-1, V)

        self.dWo = hs_flat.T @ ds_flat               # (H,V)
        self.dbo = ds_flat.sum(axis=0)               # (V,)

        dh_flat = ds_flat @ self.Wo.T                # (N*T,H)
        dh = dh_flat.reshape(N, T, H)                # (N,T,H)

        dX, self.dWx, self.dWh, self.db, dh0, dc0 = lstm_backward(dh, self.cache_lstm)

        # embedding 梯度累加
        self.dW_embed.fill(0.0)
        for n in range(N):
            for t in range(T):
                idx = input_ids[n, t]
                self.dW_embed[idx] += dX[n, t, :]

    def params_and_grads(self):
        params = [
            self.W_embed,
            self.Wx, self.Wh, self.b,
            self.Wo, self.bo,
        ]
        grads = [
            self.dW_embed,
            self.dWx, self.dWh, self.db,
            self.dWo, self.dbo,
        ]
        return params, grads


# ================================
class BiLSTMEncoderNP:
    """
    双向 LSTM 编码器 (np):
      - forward LSTM 在原序列上跑
      - backward LSTM 在反序列上跑
      - 输出在特征维拼接: (N,T,2H)
    """

    def __init__(self, input_dim, hidden_dim, weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        D, H = input_dim, hidden_dim

        # forward LSTM 参数
        self.Wx_f = np.random.randn(D, 4 * H) * weight_scale
        self.Wh_f = np.random.randn(H, 4 * H) * weight_scale
        self.b_f = np.zeros(4 * H, dtype=np.float32)

        # backward LSTM 参数（在反序列上跑）
        self.Wx_b = np.random.randn(D, 4 * H) * weight_scale
        self.Wh_b = np.random.randn(H, 4 * H) * weight_scale
        self.b_b = np.zeros(4 * H, dtype=np.float32)

        # 梯度
        self.dWx_f = np.zeros_like(self.Wx_f)
        self.dWh_f = np.zeros_like(self.Wh_f)
        self.db_f  = np.zeros_like(self.b_f)

        self.dWx_b = np.zeros_like(self.Wx_b)
        self.dWh_b = np.zeros_like(self.Wh_b)
        self.db_b  = np.zeros_like(self.b_b)

        # cache
        self.cache_f = None
        self.cache_b = None

    def forward(self, X):
        """
        X: (N,T,D)
        return: H_cat: (N,T,2H)
        """
        # forward dir
        hs_f, cs_f, cache_f = lstm_forward(X, self.Wx_f, self.Wh_f, self.b_f)  # (N,T,H)

        # backward dir: 在反序列上跑
        X_rev = X[:, ::-1, :]                    # (N,T,D)
        hs_b_rev, cs_b_rev, cache_b = lstm_forward(X_rev, self.Wx_b, self.Wh_b, self.b_b)
        # 再翻回正序
        hs_b = hs_b_rev[:, ::-1, :]              # (N,T,H)

        H_cat = np.concatenate([hs_f, hs_b], axis=2)  # (N,T,2H)

        self.cache_f = cache_f
        self.cache_b = cache_b
        return H_cat

    def backward(self, dH_cat):
        """
        dH_cat: (N,T,2H) = dL/d(H_cat)
        返回: dX: (N,T,D)
        同时填充自身参数梯度。
        """
        N, T, _ = dH_cat.shape
        H = self.hidden_dim

        dH_f = dH_cat[:, :, :H]      # (N,T,H)
        dH_b = dH_cat[:, :, H:]      # (N,T,H)

        # forward LSTM 反向
        dX_f, self.dWx_f, self.dWh_f, self.db_f, dh0_f, dc0_f = lstm_backward(
            dH_f, self.cache_f
        )

        # backward LSTM 反向：注意时间翻转
        # cache_b 是在 X_rev 上 forward 的，dH_b 需要先反序
        dH_b_rev = dH_b[:, ::-1, :]  # (N,T,H)
        dX_b_rev, self.dWx_b, self.dWh_b, self.db_b, dh0_b, dc0_b = lstm_backward(
            dH_b_rev, self.cache_b
        )
        dX_b = dX_b_rev[:, ::-1, :]  # 翻回原序

        dX = dX_f + dX_b
        return dX

    def params_and_grads(self):
        params = [
            self.Wx_f, self.Wh_f, self.b_f,
            self.Wx_b, self.Wh_b, self.b_b,
        ]
        grads = [
            self.dWx_f, self.dWh_f, self.db_f,
            self.dWx_b, self.dWh_b, self.db_b,
        ]
        return params, grads


class LinearChainCRFNP:
    """
    线性链 CRF (np)：
      - 参数：
          transitions[i,j]: y_{t-1}=i → y_t=j 的转移分数
          start_trans[k]:   y_0 = k 的起始分数
          end_trans[k]:     y_{T-1} = k 的结束分数
      - 接受 emissions: (N,T,C)，每步每标签的 emission score
    """

    def __init__(self, num_tags, weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)
        self.num_tags = num_tags
        C = num_tags

        self.transitions = np.random.randn(C, C) * weight_scale
        self.start_trans = np.zeros(C, dtype=np.float32)
        self.end_trans   = np.zeros(C, dtype=np.float32)

        self.dtransitions = np.zeros_like(self.transitions)
        self.dstart_trans = np.zeros_like(self.start_trans)
        self.dend_trans   = np.zeros_like(self.end_trans)

    def _score_gold(self, emissions, tags):
        """
        单条序列的 gold path 分数 s(x,y)
        emissions: (T,C)
        tags:      (T,)
        """
        T, C = emissions.shape
        score = self.start_trans[tags[0]] + emissions[0, tags[0]]
        for t in range(1, T):
            prev_tag = tags[t - 1]
            curr_tag = tags[t]
            score += self.transitions[prev_tag, curr_tag] + emissions[t, curr_tag]
        score += self.end_trans[tags[-1]]
        return score

    def _forward_backward(self, emissions):
        """
        前向-后向算法：
        emissions: (T,C)
        返回:
          logZ:    标配函数 log Z(x)
          log_alpha: (T,C)
          log_beta : (T,C)
        """
        T, C = emissions.shape
        # forward
        log_alpha = np.zeros((T, C), dtype=np.float32)
        log_alpha[0] = self.start_trans + emissions[0]  # (C,)
        for t in range(1, T):
            # 对前一标签求 log-sum-exp：
            # log_alpha_prev (C,) + transitions (C,C) → (C,C)
            scores = log_alpha[t - 1][:, None] + self.transitions  # (C,C)
            log_alpha[t] = logsumexp(scores, axis=0) + emissions[t]  # (C,)

        # logZ
        logZ = logsumexp(log_alpha[T - 1] + self.end_trans, axis=0)

        # backward
        log_beta = np.zeros((T, C), dtype=np.float32)
        log_beta[T - 1] = self.end_trans  # (C,)

        for t in range(T - 2, -1, -1):
            # 对下一标签求 log-sum-exp：
            # transitions (C,C) + emissions[t+1] (C,) + log_beta[t+1](C,)
            scores = (
                self.transitions
                + emissions[t + 1][None, :]
                + log_beta[t + 1][None, :]
            )  # (C,C)
            # 对 curr_tag=j 求和：sum_j exp(scores[i,j]) → axis=1
            log_beta[t] = logsumexp(scores, axis=1)

        return logZ, log_alpha, log_beta

    def loss_and_grad(self, emissions, tags, mask=None):
        """
        emissions: (N,T,C)
        tags:      (N,T)
        mask:      (N,T) 0/1，1 表示有效位置；若 None，则全 1

        返回:
          loss: 标量 (平均 NLL)
          d_emissions: 同型数组，dL/d(emissions)
        同时填充:
          self.dtransitions, self.dstart_trans, self.dend_trans
        """
        N, T, C = emissions.shape
        if mask is None:
            mask = np.ones((N, T), dtype=np.int32)

        self.dtransitions.fill(0.0)
        self.dstart_trans.fill(0.0)
        self.dend_trans.fill(0.0)
        d_emissions = np.zeros_like(emissions)

        total_loss = 0.0

        for n in range(N):
            length = int(mask[n].sum())
            e = emissions[n, :length, :]  # (L,C)
            y = tags[n, :length]          # (L,)

            logZ, log_alpha, log_beta = self._forward_backward(e)
            gold_score = self._score_gold(e, y)
            total_loss += (logZ - gold_score)

            # 状态 marginals γ_t(k) = p(y_t = k | x)
            log_gamma = log_alpha + log_beta - logZ  # (L,C)
            gamma = np.exp(log_gamma)                # (L,C)

            # d_emissions: 期望计数 - 真值 one-hot
            d_e = gamma.copy()
            for t in range(length):
                d_e[t, y[t]] -= 1.0
            d_emissions[n, :length, :] = d_e

            # 起始 / 结束的梯度: 也是期望 - 真值
            self.dstart_trans += gamma[0]      # p(y0 = k)
            self.dstart_trans[y[0]] -= 1.0

            self.dend_trans  += gamma[length - 1]   # p(y_{L-1} = k)
            self.dend_trans[y[length - 1]] -= 1.0

            # 转移 marginals ξ_t(i,j) = p(y_t=i, y_{t+1}=j | x)
            for t in range(length - 1):
                # (C,C): alpha_t(i) + trans(i,j) + emit_{t+1}(j) + beta_{t+1}(j) - logZ
                scores = (
                    log_alpha[t][:, None]
                    + self.transitions
                    + e[t + 1][None, :]
                    + log_beta[t + 1][None, :]
                    - logZ
                )
                xi = np.exp(scores)   # (C,C)
                self.dtransitions += xi

                # 真值转移计数减 1
                i = y[t]
                j = y[t + 1]
                self.dtransitions[i, j] -= 1.0

        # 平均 NLL & 梯度
        loss = total_loss / N
        d_emissions /= N
        self.dtransitions /= N
        self.dstart_trans /= N
        self.dend_trans /= N

        return loss, d_emissions

    def params_and_grads(self):
        params = [self.transitions, self.start_trans, self.end_trans]
        grads  = [self.dtransitions, self.dstart_trans, self.dend_trans]
        return params, grads

    def decode(self, emissions, mask=None):
        """
        Viterbi 解码
        emissions: (N,T,C)
        mask:      (N,T) 0/1 或 bool
        返回: list of list[int]，每个样本一条 label 序列
        """
        N, T, C = emissions.shape
        if mask is None:
            mask = np.ones((N, T), dtype=np.int32)

        paths = []

        for n in range(N):
            length = int(mask[n].sum())
            e = emissions[n, :length, :]  # (L,C)
            L = length

            # dp[t,k]: 到时间 t, 标签 k 的最佳得分
            dp = np.zeros((L, C), dtype=np.float32)
            bp = np.zeros((L, C), dtype=np.int32)  # 回溯指针

            dp[0] = self.start_trans + e[0]
            bp[0] = -1

            for t in range(1, L):
                scores = dp[t - 1][:, None] + self.transitions  # (C,C)
                dp[t] = np.max(scores, axis=0) + e[t]
                bp[t] = np.argmax(scores, axis=0)

            # 最后加 end_trans
            last_scores = dp[L - 1] + self.end_trans
            last_tag = int(np.argmax(last_scores))

            # 回溯
            best_path = [last_tag]
            for t in range(L - 1, 0, -1):
                last_tag = int(bp[t, last_tag])
                best_path.append(last_tag)
            best_path.reverse()
            paths.append(best_path)

        return paths
    

class BiLSTMCRFTaggerNP:
    """
    BiLSTM-CRF 序列标注模型 (np)：

      X (N,T,D)
        → BiLSTMEncoderNP: (N,T,2H)
        → 线性层: (N,T,num_tags) = emissions
        → LinearChainCRFNP: 计算 NLL + 梯度 + Viterbi decode
    """

    def __init__(self, input_dim, hidden_dim, num_tags,
                 weight_scale=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_tags = num_tags

        # BiLSTM 编码器
        self.encoder = BiLSTMEncoderNP(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            weight_scale=weight_scale,
            seed=seed,
        )

        # 线性层: 2H → C
        self.W_tag = np.random.randn(2 * hidden_dim, num_tags) * weight_scale
        self.b_tag = np.zeros(num_tags, dtype=np.float32)

        self.dW_tag = np.zeros_like(self.W_tag)
        self.db_tag = np.zeros_like(self.b_tag)

        # CRF 层
        self.crf = LinearChainCRFNP(num_tags=num_tags, weight_scale=weight_scale, seed=seed)

        # 缓存
        self.cache_features = None
        self.cache_emissions = None

    def forward(self, X):
        """
        只做前向，返回 emissions，用于预测或手动玩 CRF。
        X: (N,T,D)
        return: emissions: (N,T,num_tags)
        """
        features = self.encoder.forward(X)          # (N,T,2H)
        emissions = features @ self.W_tag + self.b_tag  # (N,T,C)

        self.cache_features = features
        self.cache_emissions = emissions
        return emissions

    def loss_and_backward(self, X, tags, mask=None):
        """
        完整前向 + 反向：
          - X → BiLSTM → 线性 → emissions
          - emissions, tags, mask → CRF loss & d_emissions
          - 把 d_emissions 反传回线性层 & BiLSTM
        返回:
          loss 标量
        """
        emissions = self.forward(X)                      # (N,T,C)
        loss, d_emissions = self.crf.loss_and_grad(emissions, tags, mask)

        features = self.cache_features                   # (N,T,2H)
        N, T, F = features.shape
        C = self.num_tags

        # 线性层梯度：features (N,T,F), d_emissions (N,T,C)
        feats_flat = features.reshape(-1, F)
        dem_flat   = d_emissions.reshape(-1, C)

        self.dW_tag = feats_flat.T @ dem_flat            # (F,C)
        self.db_tag = dem_flat.sum(axis=0)               # (C,)

        dfeats_flat = dem_flat @ self.W_tag.T            # (N*T,F)
        dfeatures = dfeats_flat.reshape(N, T, F)         # (N,T,2H)

        # BiLSTM 编码器反传
        dX = self.encoder.backward(dfeatures)            # (N,T,D)

        return loss

    def decode(self, X, mask=None):
        """
        给定输入 X，返回 CRF 的最优标签序列（Viterbi）
        """
        emissions = self.forward(X)
        return self.crf.decode(emissions, mask)

    def params_and_grads(self):
        # encoder 的参数和梯度
        enc_params, enc_grads = self.encoder.params_and_grads()
        # 线性层
        params = enc_params + [self.W_tag, self.b_tag]
        grads  = enc_grads  + [self.dW_tag, self.db_tag]
        # CRF
        crf_params, crf_grads = self.crf.params_and_grads()
        params += crf_params
        grads  += crf_grads
        return params, grads
    
    

# ================================
# 简单 demo：LSTM 分类训练几步
# ================================
if __name__ == "__main__":
    np.random.seed(0)

    # toy 数据：LSTMClassifierNP demo
    N, T, D, H, C = 128, 10, 5, 16, 3
    X = np.random.randn(N, T, D).astype(np.float32)
    s = X[:, -1, :].sum(axis=1)
    y = np.zeros(N, dtype=np.int64)
    y[s > 0.5] = 1
    y[s > 1.0] = 2

    model = LSTMClassifierNP(input_dim=D, hidden_dim=H, num_classes=C, seed=42)
    optimizer = SGD(lr=0.1)

    for epoch in range(20):
        scores = model.forward(X)                 # (N,C)
        loss, probs = cross_entropy_loss(scores, y)
        dscores = cross_entropy_grad(scores, y)
        model.backward(dscores)
        params, grads = model.params_and_grads()
        optimizer.step(params, grads)

        preds = np.argmax(scores, axis=1)
        acc = (preds == y).mean()
        print(f"[LSTM] Epoch {epoch+1:02d}: loss={loss:.4f}, acc={acc:.3f}")
import numpy as np

def lstm_step_forward(x_t, h_prev, c_prev, Wx, Wh, b):
    """
    单步 LSTM（常见实现）
    x_t: (N, D)
    h_prev: (N, H)
    c_prev: (N, H)
    Wx: (D, 4H)
    Wh: (H, 4H)
    b: (4H,)
    返回: h_t, c_t, cache
    """
    H = h_prev.shape[1]
    a = x_t @ Wx + h_prev @ Wh + b  # (N, 4H)

    ai = a[:, 0:H]
    af = a[:, H:2*H]
    ao = a[:, 2*H:3*H]
    ag = a[:, 3*H:4*H]

    i = 1 / (1 + np.exp(-ai))        # input gate
    f = 1 / (1 + np.exp(-af))        # forget gate
    o = 1 / (1 + np.exp(-ao))        # output gate
    g = np.tanh(ag)                  # candidate

    c_t = f * c_prev + i * g
    h_t = o * np.tanh(c_t)

    cache = (x_t, h_prev, c_prev, Wx, Wh, i, f, o, g, c_t)
    return h_t, c_t, cache


def lstm_forward(x, h0, Wx, Wh, b):
    """
    x: (N, T, D)
    h0: (N, H)
    Wx: (D, 4H)
    Wh: (H, 4H)
    b:  (4H,)
    返回: h: (N, T, H), cache_list
    """
    N, T, D = x.shape
    H = h0.shape[1]
    h = np.zeros((N, T, H))
    cache_list = []

    h_t = h0
    c_t = np.zeros_like(h0)

    for t in range(T):
        x_t = x[:, t, :]
        h_t, c_t, cache_t = lstm_step_forward(x_t, h_t, c_t, Wx, Wh, b)
        h[:, t, :] = h_t
        cache_list.append(cache_t)
    return h, cache_list
import numpy as np

def rnn_step_forward(x_t, h_prev, Wx, Wh, b):
    """
    单步 RNN: h_t = tanh(x_t Wx + h_{t-1} Wh + b)
    x_t: (N, D)
    h_prev: (N, H)
    Wx: (D, H)
    Wh: (H, H)
    b: (H,)
    返回: h_t
    """
    a = x_t @ Wx + h_prev @ Wh + b
    h_t = np.tanh(a)
    cache = (x_t, h_prev, Wx, Wh, a)
    return h_t, cache


def rnn_forward(x, h0, Wx, Wh, b):
    """
    x: (N, T, D)
    h0: (N, H)
    Wx: (D, H)
    Wh: (H, H)
    b: (H,)
    返回: h: (N, T, H), cache_list
    """
    N, T, D = x.shape
    H = h0.shape[1]
    h = np.zeros((N, T, H))
    cache_list = []
    h_t = h0
    for t in range(T):
        x_t = x[:, t, :]
        h_t, cache_t = rnn_step_forward(x_t, h_t, Wx, Wh, b)
        h[:, t, :] = h_t
        cache_list.append(cache_t)
    return h, cache_list


def gru_step_forward(x_t, h_prev, Wx, Wh, b):
    """
    单步 GRU
    x_t: (N, D)
    h_prev: (N, H)
    Wx: (D, 3H)  3个门: z, r, h~
    Wh: (H, 3H)
    b:  (3H,)
    """
    H = h_prev.shape[1]
    a = x_t @ Wx + h_prev @ Wh + b      # (N, 3H)

    az = a[:, :H]
    ar = a[:, H:2*H]
    ah = a[:, 2*H:3*H]

    z = 1 / (1 + np.exp(-az))           # update gate
    r = 1 / (1 + np.exp(-ar))           # reset gate

    # candidate hidden
    h_tilde = np.tanh(x_t @ Wx[:, 2*H:3*H] + (r * h_prev) @ Wh[:, 2*H:3*H] + b[2*H:3*H])

    # new hidden
    h_t = (1 - z) * h_prev + z * h_tilde

    cache = (x_t, h_prev, Wx, Wh, z, r, h_tilde)
    return h_t, cache


def gru_forward(x, h0, Wx, Wh, b):
    """
    x: (N, T, D)
    h0: (N, H)
    Wx: (D, 3H)
    Wh: (H, 3H)
    b:  (3H,)
    返回: h: (N, T, H), cache_list
    """
    N, T, D = x.shape
    H = h0.shape[1]
    h = np.zeros((N, T, H))
    cache_list = []

    h_t = h0
    for t in range(T):
        x_t = x[:, t, :]
        h_t, cache_t = gru_step_forward(x_t, h_t, Wx, Wh, b)
        h[:, t, :] = h_t
        cache_list.append(cache_t)
    return h, cache_list
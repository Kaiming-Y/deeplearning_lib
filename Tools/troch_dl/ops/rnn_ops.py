import torch

# ===== Vanilla RNN (tanh) =====

def rnn_step_forward(x_t, h_prev, Wx, Wh, b):
    """
    单步 RNN
    x_t:   (N, D)
    h_prev:(N, H)
    Wx:    (D, H)
    Wh:    (H, H)
    b:     (H,)
    返回: (h_t, cache)
    """
    a = x_t @ Wx + h_prev @ Wh + b
    h_t = torch.tanh(a)
    cache = (x_t, h_prev, Wx, Wh, a)
    return h_t, cache


def rnn_forward(x, h0, Wx, Wh, b):
    """
    x:  (N, T, D)
    h0: (N, H)
    返回: (h: (N, T, H), cache_list)
    """
    N, T, D = x.shape
    H = h0.shape[1]
    h = x.new_zeros(N, T, H)
    cache_list = []

    h_t = h0
    for t in range(T):
        x_t = x[:, t, :]
        h_t, cache_t = rnn_step_forward(x_t, h_t, Wx, Wh, b)
        h[:, t, :] = h_t
        cache_list.append(cache_t)
    return h, cache_list


# ===== GRU =====

def gru_step_forward(x_t, h_prev, Wx, Wh, b):
    """
    单步 GRU（3 个门：z, r, h~）
    x_t:   (N, D)
    h_prev:(N, H)
    Wx:    (D, 3H)
    Wh:    (H, 3H)
    b:     (3H,)
    """
    H = h_prev.size(1)
    a = x_t @ Wx + h_prev @ Wh + b  # (N,3H)

    az = a[:, :H]
    ar = a[:, H:2*H]
    ah = a[:, 2*H:3*H]

    z = torch.sigmoid(az)  # update
    r = torch.sigmoid(ar)  # reset

    # candidate hidden
    h_tilde = torch.tanh(
        x_t @ Wx[:, 2*H:3*H] + (r * h_prev) @ Wh[:, 2*H:3*H] + b[2*H:3*H]
    )

    h_t = (1 - z) * h_prev + z * h_tilde
    cache = (x_t, h_prev, Wx, Wh, z, r, h_tilde)
    return h_t, cache


def gru_forward(x, h0, Wx, Wh, b):
    """
    x:  (N, T, D)
    h0: (N, H)
    Wx: (D, 3H)
    Wh: (H, 3H)
    b:  (3H,)
    返回: (h: (N, T, H), cache_list)
    """
    N, T, D = x.shape
    H = h0.size(1)
    h = x.new_zeros(N, T, H)
    cache_list = []

    h_t = h0
    for t in range(T):
        x_t = x[:, t, :]
        h_t, cache_t = gru_step_forward(x_t, h_t, Wx, Wh, b)
        h[:, t, :] = h_t
        cache_list.append(cache_t)
    return h, cache_list
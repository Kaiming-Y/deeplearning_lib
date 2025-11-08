import numpy as np

def conv2d_output_shape(H, W, kH, kW, stride=1, padding=0):
    """
    计算单层 conv2d 的输出高宽
    """
    H_out = (H + 2 * padding - kH) // stride + 1
    W_out = (W + 2 * padding - kW) // stride + 1
    return H_out, W_out


def im2col_indices(x_shape, kH, kW, padding=0, stride=1):
    """
    生成 im2col 用的 index（略偏底层，但书写一次就可以复用）
    x_shape: (N, C, H, W)
    """
    N, C, H, W = x_shape
    H_out, W_out = conv2d_output_shape(H, W, kH, kW, stride, padding)

    i0 = np.repeat(np.arange(kH), kW)
    i0 = np.tile(i0, C)
    i1 = stride * np.repeat(np.arange(H_out), W_out)
    j0 = np.tile(np.arange(kW), kH * C)
    j1 = stride * np.tile(np.arange(W_out), H_out)
    i = i0.reshape(-1, 1) + i1.reshape(1, -1)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)
    k = np.repeat(np.arange(C), kH * kW).reshape(-1, 1)

    return (k, i, j)


def im2col(x, kH, kW, padding=0, stride=1):
    """
    x: (N, C, H, W)
    返回: cols: (C*kH*kW, N*H_out*W_out)
    """
    N, C, H, W = x.shape
    H_out, W_out = conv2d_output_shape(H, W, kH, kW, stride, padding)

    x_padded = np.pad(
        x,
        pad_width=((0, 0), (0, 0), (padding, padding), (padding, padding)),
        mode="constant"
    )

    k, i, j = im2col_indices(x.shape, kH, kW, padding, stride)
    cols = x_padded[:, k, i, j]  # (N, C*kH*kW, H_out*W_out)
    cols = cols.transpose(1, 2, 0).reshape(C * kH * kW, -1)
    return cols


def conv2d_forward(x, W, b=None, stride=1, padding=0):
    """
    x: (N, C_in, H, W)
    W: (C_out, C_in, kH, kW)
    b: (C_out,) or None
    """
    N, C_in, H, W_in = x.shape
    C_out, _, kH, kW = W.shape

    H_out, W_out = conv2d_output_shape(H, W_in, kH, kW, stride, padding)
    x_cols = im2col(x, kH, kW, padding, stride)                     # (C_in*kH*kW, N*H_out*W_out)
    W_cols = W.reshape(C_out, -1)                                   # (C_out, C_in*kH*kW)

    out = W_cols @ x_cols                                           # (C_out, N*H_out*W_out)
    if b is not None:
        out = out + b.reshape(-1, 1)

    out = out.reshape(C_out, H_out, W_out, N).transpose(3, 0, 1, 2) # (N, C_out, H_out, W_out)
    return out


def maxpool2d_forward(x, kH, kW, stride=2):
    """
    简单的非重叠 maxpool 实现
    x: (N, C, H, W)
    """
    N, C, H, W = x.shape
    H_out = (H - kH) // stride + 1
    W_out = (W - kW) // stride + 1

    out = np.zeros((N, C, H_out, W_out))
    for n in range(N):
        for c in range(C):
            for i in range(H_out):
                for j in range(W_out):
                    h_start = i * stride
                    w_start = j * stride
                    window = x[n, c, h_start:h_start+kH, w_start:w_start+kW]
                    out[n, c, i, j] = np.max(window)
    return out


def avgpool2d_forward(x, kH, kW, stride=2):
    """
    简单 avg pool
    x: (N, C, H, W)
    """
    N, C, H, W = x.shape
    H_out = (H - kH) // stride + 1
    W_out = (W - kW) // stride + 1

    out = np.zeros((N, C, H_out, W_out))
    for n in range(N):
        for c in range(C):
            for i in range(H_out):
                for j in range(W_out):
                    h_start = i * stride
                    w_start = j * stride
                    window = x[n, c, h_start:h_start+kH, w_start:w_start+kW]
                    out[n, c, i, j] = np.mean(window)
    return out


def global_avg_pool2d(x):
    """
    Global Avg Pool：x: (N, C, H, W) -> (N, C)
    """
    return x.mean(axis=(2, 3))


def flatten_nchw(x):
    """
    (N, C, H, W) -> (N, C*H*W)
    """
    N = x.shape[0]
    return x.reshape(N, -1)
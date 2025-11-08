import numpy as np
from Losses.classification.cross_entropy_loss import cross_entropy_loss, cross_entropy_grad


# =========================================
# ReLU forward / backward
# =========================================

def relu_forward(x):
    out = np.maximum(0, x)
    cache = x
    return out, cache


def relu_backward(dout, cache):
    x = cache
    dx = dout * (x > 0)
    return dx


# =========================================
# Linear (全连接) forward / backward
# =========================================

def linear_forward(x, W, b):
    """
    x: (N, D)
    W: (D, M)
    b: (M,)
    """
    out = x @ W + b
    cache = (x, W, b)
    return out, cache


def linear_backward(dout, cache):
    """
    dout: (N, M)
    返回:
      dx: (N, D)
      dW: (D, M)
      db: (M,)
    """
    x, W, b = cache
    dW = x.T @ dout
    db = dout.sum(axis=0)
    dx = dout @ W.T
    return dx, dW, db


# =========================================
# Flatten forward / backward
# =========================================

def flatten_forward(x):
    """
    x: (N, C, H, W)
    out: (N, C*H*W)
    """
    N = x.shape[0]
    out = x.reshape(N, -1)
    cache = x.shape
    return out, cache


def flatten_backward(dout, cache):
    """
    dout: (N, C*H*W)
    cache: 原始 shape
    """
    shape = cache
    dx = dout.reshape(shape)
    return dx


# =========================================
# 卷积层 forward / backward (naive 实现)
# =========================================

def conv2d_forward(x, w, b, conv_param):
    """
    Naive 2D 卷积 (无向量化，for 循环版，适合考试推导):

    x: (N, C_in, H, W)
    w: (F, C_in, HH, WW)
    b: (F,)
    conv_param: dict:
      - 'stride': int
      - 'pad'   : int

    返回:
      out: (N, F, H_out, W_out)
      cache: 反向所需
    """
    N, C, H, W = x.shape
    F, Cw, HH, WW = w.shape
    assert C == Cw

    stride = conv_param.get("stride", 1)
    pad = conv_param.get("pad", 0)

    # padding
    if pad > 0:
        x_pad = np.pad(
            x,
            ((0, 0), (0, 0), (pad, pad), (pad, pad)),
            mode="constant",
            constant_values=0,
        )
    else:
        x_pad = x

    H_pad, W_pad = x_pad.shape[2], x_pad.shape[3]

    H_out = 1 + (H_pad - HH) // stride
    W_out = 1 + (W_pad - WW) // stride

    out = np.zeros((N, F, H_out, W_out), dtype=np.float32)

    for n in range(N):
        for f in range(F):
            for i in range(H_out):
                h_start = i * stride
                h_end = h_start + HH
                for j in range(W_out):
                    w_start = j * stride
                    w_end = w_start + WW
                    # 取 patch: (C,HH,WW)
                    patch = x_pad[n, :, h_start:h_end, w_start:w_end]
                    out[n, f, i, j] = np.sum(patch * w[f]) + b[f]

    cache = (x, w, b, conv_param, x_pad)
    return out, cache


def conv2d_backward(dout, cache):
    """
    Naive 卷积反向传播:

    dout: (N, F, H_out, W_out)
    cache: (x, w, b, conv_param, x_pad)

    返回:
      dx: (N, C, H, W)
      dw: (F, C, HH, WW)
      db: (F,)
    """
    x, w, b, conv_param, x_pad = cache
    N, C, H, W = x.shape
    F, Cw, HH, WW = w.shape

    stride = conv_param.get("stride", 1)
    pad = conv_param.get("pad", 0)

    _, _, H_out, W_out = dout.shape

    dx_pad = np.zeros_like(x_pad)
    dw = np.zeros_like(w)
    db = np.zeros_like(b)

    # db: 对每个 filter 求和
    for f in range(F):
        db[f] = np.sum(dout[:, f, :, :])

    # dw, dx_pad
    for n in range(N):
        for f in range(F):
            for i in range(H_out):
                h_start = i * stride
                h_end = h_start + HH
                for j in range(W_out):
                    w_start = j * stride
                    w_end = w_start + WW

                    patch = x_pad[n, :, h_start:h_end, w_start:w_end]  # (C,HH,WW)
                    # 对 w 的梯度: patch * dout
                    dw[f] += patch * dout[n, f, i, j]
                    # 对 x 的梯度: w * dout，累加到 dx_pad 相应位置
                    dx_pad[n, :, h_start:h_end, w_start:w_end] += w[f] * dout[n, f, i, j]

    # 去掉 padding
    if pad > 0:
        dx = dx_pad[:, :, pad:-pad, pad:-pad]
    else:
        dx = dx_pad

    return dx, dw, db


# =========================================
# Max Pooling forward / backward
# =========================================

def maxpool2d_forward(x, pool_param):
    """
    x: (N, C, H, W)
    pool_param: dict:
      - 'pool_height'
      - 'pool_width'
      - 'stride'
    无 padding 的 max pool。

    返回:
      out: (N, C, H_out, W_out)
      cache
    """
    N, C, H, W = x.shape
    pool_height = pool_param["pool_height"]
    pool_width = pool_param["pool_width"]
    stride = pool_param["stride"]

    H_out = 1 + (H - pool_height) // stride
    W_out = 1 + (W - pool_width) // stride

    out = np.zeros((N, C, H_out, W_out), dtype=np.float32)

    for n in range(N):
        for c in range(C):
            for i in range(H_out):
                h_start = i * stride
                h_end = h_start + pool_height
                for j in range(W_out):
                    w_start = j * stride
                    w_end = w_start + pool_width
                    patch = x[n, c, h_start:h_end, w_start:w_end]  # (pool_h, pool_w)
                    out[n, c, i, j] = np.max(patch)

    cache = (x, pool_param)
    return out, cache


def maxpool2d_backward(dout, cache):
    """
    dout: (N, C, H_out, W_out)
    cache: (x, pool_param)
    返回:
      dx: (N, C, H, W)
    """
    x, pool_param = cache
    N, C, H, W = x.shape
    pool_height = pool_param["pool_height"]
    pool_width = pool_param["pool_width"]
    stride = pool_param["stride"]
    _, _, H_out, W_out = dout.shape

    dx = np.zeros_like(x)

    for n in range(N):
        for c in range(C):
            for i in range(H_out):
                h_start = i * stride
                h_end = h_start + pool_height
                for j in range(W_out):
                    w_start = j * stride
                    w_end = w_start + pool_width

                    patch = x[n, c, h_start:h_end, w_start:w_end]  # (pool_h, pool_w)
                    max_val = np.max(patch)
                    # 梯度分给最大值所在的位置（可能有多个相等最大值）
                    mask = (patch == max_val)
                    dx[n, c, h_start:h_end, w_start:w_end] += mask * dout[n, c, i, j]

    return dx


# =========================================
# 一个简单 CNN NP 模型：CNNClassifierNP
# 结构对应 torch 版 SimpleCNNClassifier
# =========================================

class CNNClassifierNP:
    """
    简单 CNN 分类器 (numpy版)，结构:

      Conv(1→16, 3x3, pad=1, stride=1) → ReLU → MaxPool(2x2)
      Conv(16→32, 3x3, pad=1, stride=1) → ReLU → MaxPool(2x2)
      Flatten → Linear(32*7*7 → 128) → ReLU → Linear(128 → num_classes)

    默认输入 (N, 1, 28, 28)，MNIST 风格。
    """

    def __init__(
        self,
        in_channels=1,
        num_classes=10,
        weight_scale=1e-2,
        seed=None,
    ):
        if seed is not None:
            np.random.seed(seed)

        self.in_channels = in_channels
        self.num_classes = num_classes

        C1, C2 = 16, 32
        HH, WW = 3, 3

        # conv1: (C1, C_in, 3, 3)
        self.W1 = np.random.randn(C1, in_channels, HH, WW) * weight_scale
        self.b1 = np.zeros(C1, dtype=np.float32)

        # conv2: (C2, C1, 3,3)
        self.W2 = np.random.randn(C2, C1, HH, WW) * weight_scale
        self.b2 = np.zeros(C2, dtype=np.float32)

        # 假设输入 28x28，经过两次 2x2 池化 → 7x7
        self.fc_input_dim = C2 * 7 * 7

        # 全连接层
        self.W3 = np.random.randn(self.fc_input_dim, 128) * weight_scale
        self.b3 = np.zeros(128, dtype=np.float32)

        self.W4 = np.random.randn(128, num_classes) * weight_scale
        self.b4 = np.zeros(num_classes, dtype=np.float32)

        # 梯度缓存
        self.dW1 = np.zeros_like(self.W1)
        self.db1 = np.zeros_like(self.b1)
        self.dW2 = np.zeros_like(self.W2)
        self.db2 = np.zeros_like(self.b2)
        self.dW3 = np.zeros_like(self.W3)
        self.db3 = np.zeros_like(self.b3)
        self.dW4 = np.zeros_like(self.W4)
        self.db4 = np.zeros_like(self.b4)

        # forward 缓存
        self.cache_conv1 = None
        self.cache_relu1 = None
        self.cache_pool1 = None

        self.cache_conv2 = None
        self.cache_relu2 = None
        self.cache_pool2 = None

        self.cache_flat = None
        self.cache_fc1 = None
        self.cache_relu3 = None
        self.cache_fc2 = None

    def forward(self, X):
        """
        X: (N, C_in, H, W)  e.g. (N,1,28,28)
        return: scores: (N, num_classes)
        """
        # ---- Conv1 ----
        conv_param1 = {"stride": 1, "pad": 1}
        out1, cache_conv1 = conv2d_forward(X, self.W1, self.b1, conv_param1)
        out1_relu, cache_relu1 = relu_forward(out1)

        # MaxPool1: 2x2, stride=2
        pool_param = {"pool_height": 2, "pool_width": 2, "stride": 2}
        out1_pool, cache_pool1 = maxpool2d_forward(out1_relu, pool_param)

        # ---- Conv2 ----
        conv_param2 = {"stride": 1, "pad": 1}
        out2, cache_conv2 = conv2d_forward(out1_pool, self.W2, self.b2, conv_param2)
        out2_relu, cache_relu2 = relu_forward(out2)

        # MaxPool2: 2x2, stride=2
        out2_pool, cache_pool2 = maxpool2d_forward(out2_relu, pool_param)

        # ---- Flatten ----
        flat, cache_flat = flatten_forward(out2_pool)

        # ---- FC1 ----
        fc1_out, cache_fc1 = linear_forward(flat, self.W3, self.b3)
        fc1_relu, cache_relu3 = relu_forward(fc1_out)

        # ---- FC2 ----
        scores, cache_fc2 = linear_forward(fc1_relu, self.W4, self.b4)

        # 保存缓存
        self.cache_conv1 = cache_conv1
        self.cache_relu1 = cache_relu1
        self.cache_pool1 = cache_pool1

        self.cache_conv2 = cache_conv2
        self.cache_relu2 = cache_relu2
        self.cache_pool2 = cache_pool2

        self.cache_flat = cache_flat
        self.cache_fc1 = cache_fc1
        self.cache_relu3 = cache_relu3
        self.cache_fc2 = cache_fc2

        return scores

    def backward(self, dscores):
        """
        dscores: (N, num_classes) = dL/dscores
        返回:
          dX: (N,C,H,W)
        同时填充 self.dW*, self.db*
        """
        # ---- FC2 ----
        dfc1_relu, self.dW4, self.db4 = linear_backward(dscores, self.cache_fc2)

        # ---- ReLU3 ----
        dfc1 = relu_backward(dfc1_relu, self.cache_relu3)

        # ---- FC1 ----
        dflat, self.dW3, self.db3 = linear_backward(dfc1, self.cache_fc1)

        # ---- Flatten ----
        dpool2 = flatten_backward(dflat, self.cache_flat)

        # ---- MaxPool2 ----
        drelu2 = maxpool2d_backward(dpool2, self.cache_pool2)

        # ---- ReLU2 ----
        dconv2 = relu_backward(drelu2, self.cache_relu2)

        # ---- Conv2 ----
        dpool1, self.dW2, self.db2 = conv2d_backward(dconv2, self.cache_conv2)

        # ---- MaxPool1 ----
        drelu1 = maxpool2d_backward(dpool1, self.cache_pool1)

        # ---- ReLU1 ----
        dconv1 = relu_backward(drelu1, self.cache_relu1)

        # ---- Conv1 ----
        dX, self.dW1, self.db1 = conv2d_backward(dconv1, self.cache_conv1)

        return dX

    def params_and_grads(self):
        params = [self.W1, self.b1,
                  self.W2, self.b2,
                  self.W3, self.b3,
                  self.W4, self.b4]
        grads = [self.dW1, self.db1,
                 self.dW2, self.db2,
                 self.dW3, self.db3,
                 self.dW4, self.db4]
        return params, grads


# =========================================
# 极简 SGD 优化器 (np)
# =========================================

class SGD:
    def __init__(self, lr=1e-2, weight_decay=0.0):
        self.lr = lr
        self.weight_decay = weight_decay

    def step(self, params, grads):
        for p, g in zip(params, grads):
            if g is None:
                continue
            update = g
            if self.weight_decay != 0.0:
                update = update + self.weight_decay * p
            p -= self.lr * update


# =========================================
# 小 demo：训练 CNNClassifierNP 几步
# =========================================
if __name__ == "__main__":
    np.random.seed(0)

    # toy 数据：MNIST 风格
    N, C, H, W = 64, 1, 28, 28
    num_classes = 10
    X = np.random.randn(N, C, H, W).astype(np.float32)
    y = np.random.randint(0, num_classes, size=(N,), dtype=np.int64)

    model = CNNClassifierNP(in_channels=1, num_classes=num_classes, seed=42)
    optimizer = SGD(lr=1e-2)

    for epoch in range(5):
        scores = model.forward(X)                 # (N,C)
        loss, _ = cross_entropy_loss(scores, y)
        dscores = cross_entropy_grad(scores, y)
        model.backward(dscores)
        params, grads = model.params_and_grads()
        optimizer.step(params, grads)

        preds = np.argmax(scores, axis=1)
        acc = (preds == y).mean()
        print(f"[CNN] Epoch {epoch+1:02d}: loss={loss:.4f}, acc={acc:.3f}")
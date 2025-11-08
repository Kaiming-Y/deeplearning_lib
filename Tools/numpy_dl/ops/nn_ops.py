import numpy as np

# ===== 线性 / 仿射 =====

def linear_forward(x, W, b=None):
    """
    x: (N, D_in)
    W: (D_in, D_out)
    b: (D_out,) or None
    """
    out = x @ W
    if b is not None:
        out = out + b.reshape(1, -1)
    return out


def linear_backward(dout, x, W, b=None):
    """
    返回 dX, dW, db
    """
    dX = dout @ W.T
    dW = x.T @ dout
    db = np.sum(dout, axis=0) if b is not None else None
    return dX, dW, db


# ===== batch normalization (training mode) =====

def batchnorm_forward(x, gamma, beta, eps=1e-5):
    """
    x: (N, D)
    gamma, beta: (D,)
    """
    mu = np.mean(x, axis=0)
    var = np.var(x, axis=0)
    x_hat = (x - mu) / np.sqrt(var + eps)
    out = gamma * x_hat + beta
    cache = (x, x_hat, mu, var, gamma, beta, eps)
    return out, cache


def batchnorm_backward(dout, cache):
    x, x_hat, mu, var, gamma, beta, eps = cache
    N, D = x.shape

    dbeta = np.sum(dout, axis=0)
    dgamma = np.sum(dout * x_hat, axis=0)

    dx_hat = dout * gamma
    dvar = np.sum(dx_hat * (x - mu) * -0.5 * (var + eps) ** (-1.5), axis=0)
    dmu = np.sum(dx_hat * -1.0 / np.sqrt(var + eps), axis=0) + dvar * np.mean(-2.0 * (x - mu), axis=0)
    dx = dx_hat / np.sqrt(var + eps) + dvar * 2.0 * (x - mu) / N + dmu / N

    return dx, dgamma, dbeta


# ===== dropout =====

def dropout_forward(x, p_drop=0.5, rng=None):
    """
    Inverted dropout: training 使用，测试时直接 identity
    """
    if rng is None:
        rng = np.random
    mask = (rng.rand(*x.shape) > p_drop).astype(float)
    out = x * mask / (1.0 - p_drop)
    cache = (mask, p_drop)
    return out, cache


def dropout_backward(dout, cache):
    mask, p_drop = cache
    return dout * mask / (1.0 - p_drop)


# ===== embedding & one-hot =====

def embedding_lookup(embedding_matrix, indices):
    """
    embedding_matrix: (V, D)
    indices: (N,) int
    """
    return embedding_matrix[indices]


def one_hot(y, num_classes):
    y = np.asarray(y, dtype=int)
    N = y.shape[0]
    out = np.zeros((N, num_classes), dtype=float)
    out[np.arange(N), y] = 1.0
    return out
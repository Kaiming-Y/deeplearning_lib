import numpy as np


# ======================
# SGD (no momentum)
# ======================

def sgd_update(params, grads, lr=1e-2, weight_decay=0.0):
    """
    最简单的 SGD 更新：p <- p - lr * (g + wd * p)
    params, grads: list of ndarray
    """
    for p, g in zip(params, grads):
        if g is None:
            continue
        if weight_decay != 0.0:
            g = g + weight_decay * p
        p -= lr * g


# ======================
# SGD with Momentum
# ======================

def init_sgd_momentum_state(params):
    """
    初始化 momentum 的速度项。
    返回: state dict，含 'v': list of ndarray
    """
    v = [np.zeros_like(p) for p in params]
    return {"v": v}


def sgd_momentum_update(params, grads, state,
                        lr=1e-2, momentum=0.9, weight_decay=0.0):
    """
    SGD + Momentum:
    v <- mu * v - lr * (g + wd * p)
    p <- p + v
    """
    v = state["v"]
    for i, (p, g) in enumerate(zip(params, grads)):
        if g is None:
            continue
        g_eff = g
        if weight_decay != 0.0:
            g_eff = g_eff + weight_decay * p
        v[i] = momentum * v[i] - lr * g_eff
        p += v[i]


# ======================
# RMSProp
# ======================

def init_rmsprop_state(params):
    """
    初始化 RMSProp 的平方梯度缓存。
    """
    cache = [np.zeros_like(p) for p in params]
    return {"cache": cache}


def rmsprop_update(params, grads, state,
                   lr=1e-3, decay=0.99, eps=1e-8, weight_decay=0.0):
    """
    RMSProp:
    cache <- decay * cache + (1-decay) * g^2
    p <- p - lr * g / sqrt(cache + eps)
    """
    cache = state["cache"]
    for i, (p, g) in enumerate(zip(params, grads)):
        if g is None:
            continue
        g_eff = g
        if weight_decay != 0.0:
            g_eff = g_eff + weight_decay * p
        cache[i] = decay * cache[i] + (1.0 - decay) * (g_eff ** 2)
        p -= lr * g_eff / (np.sqrt(cache[i] + eps))


# ======================
# Adam
# ======================

def init_adam_state(params):
    """
    初始化 Adam 的 m, v, t。
    """
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    return {"m": m, "v": v, "t": t}


def adam_update(params, grads, state,
                lr=1e-3, beta1=0.9, beta2=0.999,
                eps=1e-8, weight_decay=0.0):
    """
    Adam:
      m_t = beta1 * m_{t-1} + (1-beta1) * g
      v_t = beta2 * v_{t-1} + (1-beta2) * g^2
      m_hat = m_t / (1 - beta1^t)
      v_hat = v_t / (1 - beta2^t)
      p <- p - lr * (m_hat / (sqrt(v_hat) + eps))
    """
    m = state["m"]
    v = state["v"]
    state["t"] += 1
    t = state["t"]

    for i, (p, g) in enumerate(zip(params, grads)):
        if g is None:
            continue
        g_eff = g
        if weight_decay != 0.0:
            g_eff = g_eff + weight_decay * p

        m[i] = beta1 * m[i] + (1.0 - beta1) * g_eff
        v[i] = beta2 * v[i] + (1.0 - beta2) * (g_eff ** 2)

        m_hat = m[i] / (1.0 - beta1 ** t)
        v_hat = v[i] / (1.0 - beta2 ** t)

        p -= lr * m_hat / (np.sqrt(v_hat) + eps)
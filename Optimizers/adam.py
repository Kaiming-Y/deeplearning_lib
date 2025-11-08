# optimizers/adam.py
import numpy as np

class Adam:
    """
    Adam optimizer:
        m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
        v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
        m_hat = m_t / (1 - beta1^t)
        v_hat = v_t / (1 - beta2^t)
        p = p - lr * m_hat / (sqrt(v_hat) + eps)
    """
    def __init__(self, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = None
        self.v = None
        self.t = 0  # time step

    def step(self, params, grads):
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]

        self.t += 1
        b1, b2 = self.beta1, self.beta2

        for i, (p, g) in enumerate(zip(params, grads)):
            if g is None:
                continue
            update = g
            # L2 weight decay: 直接加到 grad 上（传统 Adam-style）
            if self.weight_decay != 0.0:
                update = update + self.weight_decay * p

            self.m[i] = b1 * self.m[i] + (1.0 - b1) * update
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * (update * update)

            # Bias correction
            m_hat = self.m[i] / (1.0 - b1 ** self.t)
            v_hat = self.v[i] / (1.0 - b2 ** self.t)

            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
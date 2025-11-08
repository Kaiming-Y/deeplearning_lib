import numpy as np

class AdamW:
    """
    AdamW: Adam + decoupled weight decay.

    和 Adam 不同的是：
    - weight_decay 不是加在 grad 上，而是单独 p -= lr * weight_decay * p
    """
    def __init__(self, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = None
        self.v = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]

        self.t += 1
        b1, b2 = self.beta1, self.beta2

        for i, (p, g) in enumerate(zip(params, grads)):
            if g is None:
                continue

            # Adam 部分
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * (g * g)

            m_hat = self.m[i] / (1.0 - b1 ** self.t)
            v_hat = self.v[i] / (1.0 - b2 ** self.t)

            # decoupled weight decay
            if self.weight_decay != 0.0:
                p -= self.lr * self.weight_decay * p

            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
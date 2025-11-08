import numpy as np

class Adagrad:
    """
    Adagrad optimizer:
        cache_t = cache_{t-1} + g_t^2
        p       = p - lr * g_t / (sqrt(cache_t) + eps)
    """
    def __init__(self, lr=0.01, eps=1e-8, weight_decay=0.0):
        self.lr = lr
        self.eps = eps
        self.weight_decay = weight_decay
        self.cache = None

    def step(self, params, grads):
        if self.cache is None:
            self.cache = [np.zeros_like(p) for p in params]

        for i, (p, g) in enumerate(zip(params, grads)):
            if g is None:
                continue
            update = g
            if self.weight_decay != 0.0:
                update = update + self.weight_decay * p

            self.cache[i] = self.cache[i] + update * update
            p -= self.lr * update / (np.sqrt(self.cache[i]) + self.eps)
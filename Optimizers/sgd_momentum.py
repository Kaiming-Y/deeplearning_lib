import numpy as np

class SGDMomentum:
    """
    SGD with classical momentum (Polyak).
    v_t = mu * v_{t-1} + g_t
    p   = p - lr * v_t
    """
    def __init__(self, lr=0.01, momentum=0.9, weight_decay=0.0):
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.v = None  # same structure as params

    def step(self, params, grads):
        if self.v is None:
            self.v = [np.zeros_like(p) for p in params]

        for i, (p, g) in enumerate(zip(params, grads)):
            if g is None:
                continue
            update = g
            if self.weight_decay != 0.0:
                update = update + self.weight_decay * p

            self.v[i] = self.momentum * self.v[i] + update
            p -= self.lr * self.v[i]
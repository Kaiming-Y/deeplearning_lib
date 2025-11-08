import numpy as np

class SGD:
    """
    Vanilla SGD without momentum.

    Usage:
        opt = SGD(lr=0.01, weight_decay=0.0)
        opt.step(params, grads)
    """
    def __init__(self, lr=0.01, weight_decay=0.0):
        self.lr = lr
        self.weight_decay = weight_decay

    def step(self, params, grads):
        """
        params: list of parameter arrays (numpy 或 torch.Tensor 都行)
        grads:  list of gradient arrays, same shapes as params
        """
        for p, g in zip(params, grads):
            if g is None:
                continue
            update = g
            # L2 weight decay: grad += wd * p
            if self.weight_decay != 0.0:
                update = update + self.weight_decay * p
            p -= self.lr * update
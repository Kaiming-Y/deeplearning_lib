import numpy as np

class Nesterov:
    """
    SGD with Nesterov momentum (NAG).
    近似形式（不重新计算前瞻梯度）：
        v_t = mu * v_{t-1} + g_t
        p   = p - lr * (mu * v_t + g_t)
    在实践/考试中足够使用。
    """
    def __init__(self, lr=0.01, momentum=0.9, weight_decay=0.0):
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.v = None

    def step(self, params, grads):
        if self.v is None:
            self.v = [np.zeros_like(p) for p in params]

        for i, (p, g) in enumerate(zip(params, grads)):
            if g is None:
                continue
            update = g
            if self.weight_decay != 0.0:
                update = update + self.weight_decay * p

            # 更新动量
            self.v[i] = self.momentum * self.v[i] + update
            # Nesterov 更新：使用 “看向前方” 的方向 mu*v + g
            p -= self.lr * (self.momentum * self.v[i] + update)
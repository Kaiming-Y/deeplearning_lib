import numpy as np

class SimpleMLP:
    """
    一个最简单的两层 MLP：
    输入层: D 维
    隐藏层: H 个神经元，ReLU 激活
    输出层: C 类分类，Softmax + CrossEntropy
    """

    def __init__(self, input_dim, hidden_dim, num_classes, weight_scale=1e-2, reg=0.0, learning_rate=1e-1):
        self.reg = reg
        self.lr = learning_rate

        # 参数初始化 (小随机数)
        self.params = {}
        self.params["W1"] = weight_scale * np.random.randn(input_dim, hidden_dim)
        self.params["b1"] = np.zeros(hidden_dim)
        self.params["W2"] = weight_scale * np.random.randn(hidden_dim, num_classes)
        self.params["b2"] = np.zeros(num_classes)

    # ---------- 前向传播 ----------
    def forward(self, X):
        """
        X: (N, D)
        返回:
          scores: (N, C)
          cache:  反向传播要用的中间结果
        """
        W1, b1 = self.params["W1"], self.params["b1"]
        W2, b2 = self.params["W2"], self.params["b2"]

        # 第一层: 线性 + ReLU
        z1 = X.dot(W1) + b1          # (N, H)
        h1 = np.maximum(0, z1)       # ReLU

        # 第二层: 线性 (scores)
        scores = h1.dot(W2) + b2     # (N, C)

        cache = (X, z1, h1, scores)
        return scores, cache

    # ---------- loss + 反向传播 ----------
    def loss(self, X, y):
        """
        计算:
          - Softmax CrossEntropy loss (+ L2 正则)
          - 对所有参数的梯度
        """
        W1, b1 = self.params["W1"], self.params["b1"]
        W2, b2 = self.params["W2"], self.params["b2"]

        N = X.shape[0]

        # 前向
        scores, cache = self.forward(X)
        X_, z1, h1, _ = cache

        # Softmax
        scores_shift = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(scores_shift)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)  # (N, C)

        # Cross-Entropy loss
        correct_logprobs = -np.log(probs[np.arange(N), y])
        data_loss = np.mean(correct_logprobs)
        reg_loss = self.reg * (np.sum(W1 * W1) + np.sum(W2 * W2))
        loss = data_loss + reg_loss

        # ---------- 反向传播 ----------
        grads = {}

        # d scores
        dscores = probs
        dscores[np.arange(N), y] -= 1      # dL/dscores
        dscores /= N                       # 平均

        # 第二层梯度: W2, b2, 以及传回 h1
        grads["W2"] = h1.T.dot(dscores) + 2 * self.reg * W2   # (H, C)
        grads["b2"] = np.sum(dscores, axis=0)                 # (C,)

        dh1 = dscores.dot(W2.T)            # (N, H)

        # ReLU 的反向：z1 <= 0 的地方梯度为 0
        dz1 = dh1
        dz1[z1 <= 0] = 0

        # 第一层梯度: W1, b1
        grads["W1"] = X_.T.dot(dz1) + 2 * self.reg * W1       # (D, H)
        grads["b1"] = np.sum(dz1, axis=0)                     # (H,)

        return loss, grads

    # ---------- 一步梯度更新 ----------
    def step(self, grads):
        for k in self.params:
            self.params[k] -= self.lr * grads[k]

    # ---------- 简单训练循环 ----------
    def train(self, X, y, num_iters=1000, batch_size=64, verbose=False):
        N = X.shape[0]
        loss_history = []

        for it in range(num_iters):
            batch_idx = np.random.choice(N, batch_size, replace=True)
            X_batch = X[batch_idx]
            y_batch = y[batch_idx]

            loss, grads = self.loss(X_batch, y_batch)
            self.step(grads)
            loss_history.append(loss)

            if verbose and it % 100 == 0:
                print(f"Iter {it}, loss = {loss:.4f}")

        return loss_history

    # ---------- 预测 ----------
    def predict(self, X):
        scores, _ = self.forward(X)
        y_pred = np.argmax(scores, axis=1)
        return y_pred


class FlexibleMLP:
    """
    可自定义层数的多层感知机 (MLP)
    支持 ReLU 激活 + Softmax Loss
    """

    def __init__(self, layer_dims, reg=1e-3, lr=1e-2, weight_scale=1e-2):
        """
        layer_dims: 列表 [D, H1, H2, ..., C]
        """
        self.num_layers = len(layer_dims) - 1
        self.params = {}
        self.reg = reg
        self.lr = lr

        for i in range(self.num_layers):
            self.params[f"W{i+1}"] = weight_scale * np.random.randn(layer_dims[i], layer_dims[i+1])
            self.params[f"b{i+1}"] = np.zeros(layer_dims[i+1])

    def relu(self, x):
        return np.maximum(0, x)

    def softmax(self, x):
        x -= np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(x)
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def loss(self, X, y):
        """
        前向 + 反向传播，返回 loss 和梯度
        """
        cache = {}
        out = X

        # ---------- Forward ----------
        for i in range(1, self.num_layers):
            W, b = self.params[f"W{i}"], self.params[f"b{i}"]
            z = out.dot(W) + b
            out = self.relu(z)
            cache[f"z{i}"], cache[f"a{i-1}"] = z, out
        # last layer (no ReLU)
        W_last, b_last = self.params[f"W{self.num_layers}"], self.params[f"b{self.num_layers}"]
        scores = out.dot(W_last) + b_last

        # ---------- Softmax loss ----------
        N = X.shape[0]
        probs = self.softmax(scores)
        loss = -np.mean(np.log(probs[np.arange(N), y]))
        loss += self.reg * sum(np.sum(W**2) for W in self.params.values() if W.ndim == 2)

        # ---------- Backward ----------
        grads = {}
        dscores = probs
        dscores[np.arange(N), y] -= 1
        dscores /= N

        dh = dscores
        for i in reversed(range(1, self.num_layers + 1)):
            W, b = self.params[f"W{i}"], self.params[f"b{i}"]
            a_prev = X if i == 1 else cache[f"a{i-2}"]

            grads[f"W{i}"] = a_prev.T.dot(dh) + 2 * self.reg * W
            grads[f"b{i}"] = np.sum(dh, axis=0)

            if i > 1:
                dz = dh.dot(W.T)
                dz[cache[f"z{i-1}"] <= 0] = 0  # ReLU backward
                dh = dz

        return loss, grads

    def step(self, grads):
        for k in grads:
            self.params[k] -= self.lr * grads[k]

    def train(self, X, y, num_iters=1000, batch_size=128, verbose=False):
        N = X.shape[0]
        for it in range(num_iters):
            idx = np.random.choice(N, batch_size, replace=True)
            Xb, yb = X[idx], y[idx]
            loss, grads = self.loss(Xb, yb)
            self.step(grads)
            if verbose and it % 100 == 0:
                print(f"Iter {it}: loss={loss:.4f}")

    def predict(self, X):
        out = X
        for i in range(1, self.num_layers):
            out = self.relu(out.dot(self.params[f"W{i}"]) + self.params[f"b{i}"])
        scores = out.dot(self.params[f"W{self.num_layers}"]) + self.params[f"b{self.num_layers}"]
        return np.argmax(scores, axis=1)
import numpy as np


def svm_loss_naive(W, X, y, reg=0.0, delta=1.0):
    """
    Naive implementation of the multiclass SVM loss function (with gradient),
    using explicit for-loops for clarity.

    Parameters:
        W: Weight matrix of shape (D, C)
        X: Data matrix of shape (N, D)
        y: Vector of training labels of shape (N,)
        reg: Regularization strength (L2)
        delta: Margin threshold, typically set to 1

    Returns:
        loss: Scalar value representing the SVM loss
        dW: Gradient with respect to W, same shape as W
    """
    num_train = X.shape[0]
    num_classes = W.shape[1]
    dW = np.zeros_like(W)

    loss = 0.0

    for i in range(num_train):
        scores = X[i].dot(W)               # (C,)
        correct_class_score = scores[y[i]]
        for j in range(num_classes):
            if j == y[i]:
                continue
            margin = scores[j] - correct_class_score + delta
            if margin > 0:
                loss += margin
                # 梯度部分：
                dW[:, j] += X[i]          # 对错误类 j，loss 对 W_j 的导数是 +x_i
                dW[:, y[i]] -= X[i]       # 对正确类 y_i，loss 对 W_y 的导数是 -x_i

    # 取平均
    loss /= num_train
    dW /= num_train

    # 加上 L2 正则项
    loss += reg * np.sum(W * W)
    dW += 2 * reg * W

    return loss, dW

def svm_loss_vectorized(W, X, y, reg=0.0, delta=1.0):
    """
    Vectorized implementation of the multiclass SVM loss function (with gradient).

    Parameters:
        W: Weight matrix of shape (D, C)
        X: Data matrix of shape (N, D)
        y: Vector of training labels of shape (N,)
        reg: Regularization strength (L2)
        delta: Margin threshold, typically set to 1

    Returns:
        loss: Scalar value representing the SVM loss
        dW: Gradient with respect to W, same shape as W
    """
    num_train = X.shape[0]

    # 1) 计算所有样本的 scores: (N, C)
    scores = X.dot(W)

    # 2) 取出每个样本的正确类别分数：(N, 1) 为了广播方便
    correct_class_scores = scores[np.arange(num_train), y].reshape(-1, 1)

    # 3) 计算所有 margin: (N, C)
    margins = scores - correct_class_scores + delta
    margins[np.arange(num_train), y] = 0  # 正确类的 margin 置 0

    # 4) 只保留 >0 的部分
    margins = np.maximum(0, margins)

    # 5) loss = 所有 margin 求和 / N + 正则项
    loss = np.sum(margins) / num_train
    loss += reg * np.sum(W * W)

    # ====== 下面是梯度部分 ======
    # 对于 margin > 0 的位置，梯度系数为 1，否则为 0
    binary = (margins > 0).astype(float)       # (N, C)

    # 每一行中，有多少个 j 让 margin > 0
    row_sum = np.sum(binary, axis=1)           # (N,)

    # 对每个样本的正确类别列，梯度要减去 row_sum 次 x_i
    binary[np.arange(num_train), y] = -row_sum

    # 现在 dW = X^T * binary
    dW = X.T.dot(binary) / num_train

    # 正则项
    dW += 2 * reg * W

    return loss, dW
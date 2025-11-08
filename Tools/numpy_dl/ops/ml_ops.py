import numpy as np
from ..math_utils import sigmoid

def logistic_decision_function(X, w, b):
    """
    X: (N, D)
    w: (D,)
    b: scalar
    返回 prob: (N,)
    """
    scores = X @ w + b
    return sigmoid(scores)


def svm_decision_function(X, w, b):
    """
    X: (N, D)
    w: (D,)
    b: scalar
    返回 margin scores: (N,)
    """
    return X @ w + b


def svm_predict(X, w, b):
    """
    二分类 SVM，符号决定 label {-1, +1}
    """
    scores = svm_decision_function(X, w, b)
    return np.where(scores >= 0, 1, -1)
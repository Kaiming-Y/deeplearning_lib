import torch
from ..activations import sigmoid

def logistic_decision_function(X: torch.Tensor,
                               w: torch.Tensor,
                               b: torch.Tensor):
    """
    X: (N, D)
    w: (D,)
    b: scalar tensor or (1,)
    返回: probs: (N,)
    """
    scores = X @ w + b
    return sigmoid(scores)


def svm_decision_function(X: torch.Tensor,
                          w: torch.Tensor,
                          b: torch.Tensor):
    """
    二分类线性 SVM 的决策函数（margin score）
    返回: scores: (N,)
    """
    return X @ w + b


def svm_predict(X: torch.Tensor,
                w: torch.Tensor,
                b: torch.Tensor):
    """
    基于决策函数预测 {-1, +1}
    """
    scores = svm_decision_function(X, w, b)
    return torch.where(scores >= 0, torch.tensor(1., device=X.device), torch.tensor(-1., device=X.device))
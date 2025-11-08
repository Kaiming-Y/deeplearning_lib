import torch
import torch.nn.functional as F
from math import sqrt, pi

# ===== 基本激活 =====

def relu(x):
    return F.relu(x)

def relu_grad(x):
    return (x > 0).float()


def leaky_relu(x, negative_slope=0.01):
    return F.leaky_relu(x, negative_slope=negative_slope)

def leaky_relu_grad(x, negative_slope=0.01):
    grad = torch.ones_like(x)
    grad[x < 0] = negative_slope
    return grad


def sigmoid(x):
    return torch.sigmoid(x)

def sigmoid_grad(x):
    s = torch.sigmoid(x)
    return s * (1 - s)


def tanh(x):
    return torch.tanh(x)

def tanh_grad(x):
    t = torch.tanh(x)
    return 1 - t.pow(2)


def softmax(x, dim=-1):
    return F.softmax(x, dim=dim)


def log_softmax(x, dim=-1):
    return F.log_softmax(x, dim=dim)


# ===== GELU (approx) =====

def gelu(x):
    """
    使用 GPT/Transformer 常用的 GELU 近似实现
    """
    return 0.5 * x * (1.0 + torch.tanh(
        sqrt(2.0 / pi) * (x + 0.044715 * (x ** 3))
    ))
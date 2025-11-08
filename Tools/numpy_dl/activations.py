import numpy as np
from .math_utils import sigmoid, softmax


def relu(x):
    return np.maximum(0, x)

def relu_grad(x):
    return (x > 0).astype(float)


def leaky_relu(x, negative_slope=0.01):
    return np.where(x > 0, x, negative_slope * x)

def leaky_relu_grad(x, negative_slope=0.01):
    grad = np.ones_like(x)
    grad[x < 0] = negative_slope
    return grad


def tanh(x):
    return np.tanh(x)

def tanh_grad(x):
    t = np.tanh(x)
    return 1 - t ** 2


def sigmoid_grad(x):
    s = sigmoid(x)
    return s * (1 - s)


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)

def softplus_grad(x):
    return sigmoid(x)


def gelu(x):
    """
    Gaussian Error Linear Unit (approx version used in transformers)
    """
    return 0.5 * x * (1.0 + np.tanh(
        np.sqrt(2 / np.pi) * (x + 0.044715 * (x ** 3))
    ))


def softmax_logits(x, axis=-1):
    return softmax(x, axis=axis)


def log_softmax(x, axis=-1):
    x = np.asarray(x)
    x = x - np.max(x, axis=axis, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(x), axis=axis, keepdims=True))
    return x - log_sum_exp
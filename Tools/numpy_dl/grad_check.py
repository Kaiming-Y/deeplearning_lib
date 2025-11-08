import numpy as np

def numerical_gradient(f, x, eps=1e-5):
    """
    f: function that accepts x and returns scalar
    x: ndarray
    """
    grad = np.zeros_like(x, dtype=float)
    it = np.nditer(x, flags=['multi_index'], op_flags=['readwrite'])
    while not it.finished:
        idx = it.multi_index
        old_val = x[idx]

        x[idx] = old_val + eps
        fx_plus = f(x)
        x[idx] = old_val - eps
        fx_minus = f(x)

        grad[idx] = (fx_plus - fx_minus) / (2 * eps)
        x[idx] = old_val
        it.iternext()
    return grad


def relative_error(grad_analytic, grad_num, eps=1e-12):
    num = np.linalg.norm(grad_analytic - grad_num)
    denom = np.linalg.norm(grad_analytic) + np.linalg.norm(grad_num) + eps
    return num / denom
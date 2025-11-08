from typing import Callable, Optional, Dict, Any, Tuple

import numpy as np
from scipy import optimize


def minimize_function(
    func: Callable[[np.ndarray], float],
    x0: np.ndarray,
    method: str = "BFGS",
    jac: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    options: Optional[Dict[str, Any]] = None,
    callback: Optional[Callable[[np.ndarray], None]] = None,
) -> optimize.OptimizeResult:
    """
    对标 scipy.optimize.minimize 的简单封装。

    func  : f(x) -> scalar
    x0    : 初始点 (D,)
    method: 优化方法，比如 "BFGS", "L-BFGS-B", "CG"
    jac   : f'(x) -> grad (D,)；若为 None 则用数值梯度
    options: 传给 minimize 的 options
    callback: 每次迭代后调用 callback(xk)
    """
    if options is None:
        options = {}

    result = optimize.minimize(
        fun=func,
        x0=x0,
        method=method,
        jac=jac,
        callback=callback,
        options=options,
    )
    return result


# ============ 二分类 Logistic Regression ============

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """数值稳定的 sigmoid。"""
    # 避免 overflow
    z = np.clip(z, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def logistic_regression_scipy(
    X: np.ndarray,
    y: np.ndarray,
    reg: float = 0.0,
    add_intercept: bool = True,
    method: str = "L-BFGS-B",
    options: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, optimize.OptimizeResult]:
    """
    用 scipy.optimize.minimize 训练一个简单的二分类 Logistic Regression。

    参数
    ----
    X : (N, D)
    y : (N,) in {0,1}
    reg: L2 正则系数 λ
    add_intercept: 是否给特征加一列常数 1 作为 bias
    method: 优化算法（默认 L-BFGS-B）
    options: 传给 minimize 的 options

    返回
    ----
    w : (D (+1),) 参数向量（若 add_intercept=True，则第一维是 bias）
    result : OptimizeResult（包含 fun, nit, success 等）
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    assert set(np.unique(y)).issubset({0.0, 1.0}), "y 必须是 {0,1}"

    N, D = X.shape

    if add_intercept:
        X_design = np.hstack([np.ones((N, 1)), X])  # (N, D+1)
    else:
        X_design = X

    D_w = X_design.shape[1]

    if options is None:
        options = {"maxiter": 200}

    # 负对数似然 + L2 正则
    def loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        # w: (D_w,)
        z = X_design @ w  # (N,)
        p = _sigmoid(z)   # 预测 P(y=1|x)

        # 负对数似然
        # 加一点 epsilon 防止 log(0)
        eps = 1e-12
        neg_log_likelihood = -np.sum(
            y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps)
        )

        # L2 正则：不正则化 bias 项（w[0]）
        w_reg = w.copy()
        if add_intercept:
            w_reg[0] = 0.0
        reg_term = 0.5 * reg * np.sum(w_reg ** 2)

        loss = neg_log_likelihood + reg_term

        # 梯度：X^T (p - y) + λ w_reg
        grad = X_design.T @ (p - y) + reg * w_reg

        return loss, grad

    w0 = np.zeros(D_w, dtype=float)

    result = optimize.minimize(
        fun=lambda w: loss_and_grad(w)[0],
        x0=w0,
        method=method,
        jac=lambda w: loss_and_grad(w)[1],
        options=options,
    )

    w_opt = result.x
    return w_opt, result
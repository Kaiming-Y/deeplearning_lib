# numpy_dl/adv_utils.py

import numpy as np


def fgsm_attack(x, grad_x, epsilon, clip_min=0.0, clip_max=1.0):
    """
    Fast Gradient Sign Method (FGSM).
    
    参数
    ----
    x       : 原始输入，ndarray，形状 (N, ...) 或 (...)
    grad_x  : dL/dx，和 x 同形状的 ndarray
    epsilon : 扰动半径（L_inf 范数下）
    clip_min: 对抗样本裁剪下界
    clip_max: 对抗样本裁剪上界

    返回
    ----
    x_adv   : 对抗样本，ndarray
    """
    x_adv = x + epsilon * np.sign(grad_x)
    x_adv = np.clip(x_adv, clip_min, clip_max)
    return x_adv


def fgsm_attack_from_grad_fn(x, y, loss_grad_fn,
                             epsilon, clip_min=0.0, clip_max=1.0):
    """
    FGSM（通过一个梯度函数计算 grad_x）。
    
    参数
    ----
    x           : 原始输入 ndarray
    y           : 标签（形状和 loss_grad_fn 期望一致）
    loss_grad_fn: 函数，loss_grad_fn(x, y) -> dL/dx (ndarray)
                  你可以在外面根据自己的模型手写该梯度。
    epsilon     : 扰动半径（L_inf）
    clip_min    : 对抗样本裁剪下界
    clip_max    : 对抗样本裁剪上界

    返回
    ----
    x_adv       : 对抗样本 ndarray
    """
    grad_x = loss_grad_fn(x, y)
    return fgsm_attack(x, grad_x, epsilon, clip_min=clip_min, clip_max=clip_max)


def linf_project(x_adv, x_orig, epsilon, clip_min=0.0, clip_max=1.0):
    """
    将 x_adv 投影回以 x_orig 为中心、L_inf 半径 epsilon 的球内，
    并裁剪到 [clip_min, clip_max] 区间。

    参数
    ----
    x_adv   : 当前对抗样本
    x_orig  : 原始干净样本
    epsilon : L_inf 半径
    clip_min: 裁剪下界
    clip_max: 裁剪上界

    返回
    ----
    x_proj  : 投影并裁剪后的样本
    """
    delta = x_adv - x_orig
    delta = np.clip(delta, -epsilon, epsilon)
    x_proj = x_orig + delta
    x_proj = np.clip(x_proj, clip_min, clip_max)
    return x_proj


def pgd_attack(x, y, loss_grad_fn,
               epsilon=0.3, alpha=0.01, num_iters=40,
               random_start=True,
               clip_min=0.0, clip_max=1.0, rng=None):
    """
    Projected Gradient Descent (PGD) 对抗攻击（L_inf 范数约束）。

    这里不依赖自动求导，而是通过外部提供的 loss_grad_fn 获取 dL/dx。

    参数
    ----
    x           : 原始输入 ndarray
    y           : 标签（传给 loss_grad_fn）
    loss_grad_fn: 函数，loss_grad_fn(x_adv, y) -> dL/dx_adv (ndarray)
    epsilon     : L_inf 半径
    alpha       : 每步更新步长
    num_iters   : 步数
    random_start: 是否从 epsilon 球内随机初始化
    clip_min    : 像素/特征下界
    clip_max    : 像素/特征上界
    rng         : np.random.RandomState 或 None

    返回
    ----
    x_adv       : 对抗样本 ndarray
    """
    if rng is None:
        rng = np.random

    x = x.astype(np.float32, copy=False)
    x_orig = x.copy()

    # 初始化
    if random_start:
        # 在 [-epsilon, epsilon] 上加随机扰动，再裁剪
        noise = rng.uniform(low=-epsilon, high=epsilon, size=x.shape)
        x_adv = np.clip(x_orig + noise, clip_min, clip_max)
    else:
        x_adv = x_orig.copy()

    for _ in range(num_iters):
        # 计算当前对抗样本的梯度 dL/dx_adv
        grad_x = loss_grad_fn(x_adv, y)

        # 梯度上升一步（增加 loss），再投影和裁剪
        x_adv = x_adv + alpha * np.sign(grad_x)
        x_adv = linf_project(x_adv, x_orig, epsilon,
                             clip_min=clip_min, clip_max=clip_max)

    return x_adv
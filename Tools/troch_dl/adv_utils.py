import torch
from torch import nn


def fgsm_attack(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    loss_fn,
    epsilon: float,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
):
    """
    FGSM 对抗攻击：x_adv = x + epsilon * sign(grad_x)

    model   : 返回 logits 的 nn.Module
    x       : (N, ...) 输入
    y       : 标签 (N,)
    loss_fn : 函数，loss_fn(logits, y) -> scalar
    epsilon : L_inf 扰动半径
    """
    model.eval()
    x_adv = x.detach().clone()
    x_adv.requires_grad_(True)

    logits = model(x_adv)
    loss = loss_fn(logits, y)
    loss.backward()

    grad_sign = x_adv.grad.sign()
    x_adv = x_adv + epsilon * grad_sign
    x_adv = x_adv.clamp(clip_min, clip_max).detach()

    return x_adv


def pgd_attack(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    loss_fn,
    epsilon: float = 0.3,
    alpha: float = 0.01,
    num_iters: int = 40,
    random_start: bool = True,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
):
    """
    PGD 攻击（L_inf 范数）。
    model   : 返回 logits 的 nn.Module
    x       : 干净样本 (N, ...)
    y       : 标签 (N,)
    loss_fn : loss 函数
    epsilon : L_inf 半径
    alpha   : 每步步长
    num_iters: 迭代步数
    random_start: 是否从 epsilon 球内随机初始化
    """
    model.eval()
    x_orig = x.detach()
    if random_start:
        # 在 [-epsilon, epsilon] 上随机扰动
        delta = torch.empty_like(x_orig).uniform_(-epsilon, epsilon)
        x_adv = (x_orig + delta).clamp(clip_min, clip_max)
    else:
        x_adv = x_orig.clone()

    for _ in range(num_iters):
        x_adv.requires_grad_(True)
        logits = model(x_adv)
        loss = loss_fn(logits, y)
        loss.backward()

        with torch.no_grad():
            grad_sign = x_adv.grad.sign()
            x_adv = x_adv + alpha * grad_sign
            # 投影回 L_inf 球
            delta = torch.clamp(x_adv - x_orig, min=-epsilon, max=epsilon)
            x_adv = (x_orig + delta).clamp(clip_min, clip_max)

        x_adv = x_adv.detach()

    return x_adv
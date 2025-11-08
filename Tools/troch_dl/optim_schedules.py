import math
from torch.optim.lr_scheduler import LambdaLR, StepLR, CosineAnnealingLR
from torch.optim import Optimizer


def constant_scheduler(optimizer: Optimizer):
    """
    恒定学习率：只是为了接口统一，始终返回 factor = 1.0。
    """
    return LambdaLR(optimizer, lr_lambda=lambda step: 1.0)


def step_decay_scheduler(
    optimizer: Optimizer,
    step_size: int,
    gamma: float = 0.1,
):
    """
    每 step_size 个 step，把 lr *= gamma。
    等价于 PyTorch 内置 StepLR。
    """
    return StepLR(optimizer, step_size=step_size, gamma=gamma)


def cosine_annealing_scheduler(
    optimizer: Optimizer,
    T_max: int,
    eta_min: float = 0.0,
):
    """
    余弦退火学习率调度器，直接用 CosineAnnealingLR。
    """
    return CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)


def transformer_warmup_scheduler(
    optimizer: Optimizer,
    d_model: int,
    warmup_steps: int,
):
    """
    Transformer 论文里的经典 warmup 策略。
    注意：LambdaLR 是对 base_lr 乘以这个 factor。
    建议将 optimizer 的初始 lr 设为 1.0，然后外部乘一个整体 scale。
    即：实际 lr = lr_scale * factor(step)。

    factor(step) = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)
    """
    d_model = float(d_model)
    warmup_steps = float(warmup_steps)

    def lr_lambda(step: int):
        if step <= 0:
            step = 1
        step = float(step)
        return (d_model ** -0.5) * min(step ** -0.5,
                                       step * (warmup_steps ** -1.5))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)
# numpy_dl/schedules.py

import numpy as np


def constant_lr(lr):
    """
    返回一个函数: lr_fn(step) -> lr
    """
    def lr_fn(step):
        return lr
    return lr_fn


def step_decay_lr(initial_lr, drop_rate=0.1, drop_every=30):
    """
    每 drop_every 步，将 lr 乘以 drop_rate。
    """
    def lr_fn(step):
        k = step // max(1, drop_every)
        return initial_lr * (drop_rate ** k)
    return lr_fn


def cosine_annealing_lr(initial_lr, T_max, min_lr=0.0):
    """
    余弦退火学习率。
    step: 0..T_max
    """
    def lr_fn(step):
        step = min(step, T_max)
        cos_inner = np.pi * step / T_max
        return min_lr + 0.5 * (initial_lr - min_lr) * (1.0 + np.cos(cos_inner))
    return lr_fn


def transformer_warmup_lr(d_model, warmup_steps):
    """
    经典 Transformer 学习率 schedule（除去 overall scale）。
    原公式： lr = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)
    这里返回的 lr_fn 直接输出该值，可由你在外部再乘一个 factor。
    """
    d_model = float(d_model)
    warmup_steps = float(warmup_steps)

    def lr_fn(step):
        step = max(1.0, float(step))
        return (d_model ** -0.5) * min(step ** -0.5,
                                       step * (warmup_steps ** -1.5))
    return lr_fn
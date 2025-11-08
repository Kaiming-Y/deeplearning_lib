import torch
from torch.optim import SGD, Adam, AdamW

def create_optimizer(params, name="adam", lr=1e-3, weight_decay=0.0, momentum=0.9):
    name = name.lower()
    if name == "sgd":
        return SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    elif name == "adam":
        return Adam(params, lr=lr, weight_decay=weight_decay)
    elif name == "adamw":
        return AdamW(params, lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {name}")


def create_linear_warmup_cosine_scheduler(optimizer, warmup_steps, total_steps, min_lr=0.0):
    """
    返回一个 step 函数：step(curr_step)
    """
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        # cosine decay
        return min_lr + 0.5 * (1.0 - min_lr) * (1.0 + torch.cos(torch.tensor(progress * 3.1415926535)))
    def scheduler_step(step):
        factor = lr_lambda(step).item()
        for param_group in optimizer.param_groups:
            param_group["lr"] = param_group.get("base_lr", param_group["lr"]) * factor
    return scheduler_step


# ===== 手写简单 SGD step（针对裸 tensor） =====

def sgd_step(params, grads, lr=1e-2):
    """
    params, grads: list[Tensor]
    手写一行 SGD 更新，不依赖 torch.optim（方便理论题）
    """
    with torch.no_grad():
        for p, g in zip(params, grads):
            p -= lr * g
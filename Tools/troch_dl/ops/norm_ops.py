import torch
import torch.nn.functional as F

# ====================
# Layer Normalization
# ====================

def layer_norm(x, eps: float = 1e-5):
    """
    不带可学习参数的 LayerNorm
    x: (..., D)
    返回: (x_hat, mean, var)
    """
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    x_hat = (x - mean) / torch.sqrt(var + eps)
    return x_hat, mean, var


def layer_norm_affine(x, gamma, beta, eps: float = 1e-5):
    """
    带 gamma/beta 的 LayerNorm（Transformer 常用）
    x: (..., D)
    gamma, beta: (D,)
    """
    x_hat, mean, var = layer_norm(x, eps=eps)
    # 广播到最后一维
    while gamma.dim() < x_hat.dim():
        gamma = gamma.unsqueeze(0)
        beta = beta.unsqueeze(0)
    y = x_hat * gamma + beta
    cache = (x_hat, gamma, beta, mean, var, eps)
    return y, cache


# ====================
# Group Normalization (for CNN)
# ====================

def group_norm(x, num_groups: int, eps: float = 1e-5):
    """
    x: (N, C, H, W)
    num_groups: 分组数，C 必须可被整除
    返回: (x_hat, mean, var)
    """
    N, C, H, W = x.shape
    assert C % num_groups == 0, "C must be divisible by num_groups"
    x_reshaped = x.view(N, num_groups, C // num_groups, H, W)
    mean = x_reshaped.mean(dim=(2, 3, 4), keepdim=True)
    var = x_reshaped.var(dim=(2, 3, 4), keepdim=True, unbiased=False)

    x_hat = (x_reshaped - mean) / torch.sqrt(var + eps)
    x_hat = x_hat.view(N, C, H, W)
    return x_hat, mean, var


# ====================
# 正则化
# ====================

def l2_regularization(params, weight_decay: float):
    """
    params: iterable of Tensor
    返回： weight_decay * sum ||W||^2 （标量 Tensor）
    """
    reg = torch.tensor(0.0, device=list(params)[0].device)
    for p in params:
        reg = reg + (p ** 2).sum()
    return weight_decay * reg


def l1_regularization(params, weight_decay: float):
    reg = torch.tensor(0.0, device=list(params)[0].device)
    for p in params:
        reg = reg + p.abs().sum()
    return weight_decay * reg


# ====================
# Label smoothing
# ====================

def label_smoothing(labels: torch.Tensor, num_classes: int, smoothing: float = 0.1):
    """
    labels: (N,) long
    返回: (N, num_classes) 的 soft labels
    """
    N = labels.size(0)
    eps = smoothing
    smooth_value = eps / (num_classes - 1)
    y_smooth = torch.full((N, num_classes),
                          smooth_value,
                          dtype=torch.float,
                          device=labels.device)
    y_smooth.scatter_(1, labels.view(-1, 1), 1.0 - eps)
    return y_smooth
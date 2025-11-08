import torch
import torch.nn.functional as F

# ===== 线性 / 仿射 =====

def linear(x, weight, bias=None):
    """
    x: (N, D_in)
    weight: (D_out, D_in) 或 (D_in, D_out)
    默认视为 (D_in, D_out)，与 nn.Linear 一致
    """
    if weight.shape[0] == x.shape[1]:
        # (D_in, D_out)
        out = x @ weight
    else:
        # (D_out, D_in) -> 先转置
        out = x @ weight.t()
    if bias is not None:
        out = out + bias
    return out


# ===== BatchNorm（functional） =====

def batchnorm_1d(x, running_mean, running_var, weight, bias, training=True, momentum=0.1, eps=1e-5):
    """
    x: (N, C)
    running_mean / running_var: (C,)
    weight / bias: (C,)
    """
    return F.batch_norm(
        x, running_mean, running_var, weight, bias,
        training=training, momentum=momentum, eps=eps
    )


# ===== Dropout =====

def dropout(x, p=0.5, training=True):
    return F.dropout(x, p=p, training=training)


# ===== Embedding =====

def embedding(embedding_weight, indices):
    """
    embedding_weight: (V, D)
    indices: (N,) long
    """
    return F.embedding(indices, embedding_weight)


# ===== Conv / Pool 可按需补充 =====

def conv2d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    return F.conv2d(x, weight, bias=bias, stride=stride, padding=padding,
                    dilation=dilation, groups=groups)


def max_pool2d(x, kernel_size, stride=None, padding=0):
    return F.max_pool2d(x, kernel_size, stride=stride, padding=padding)
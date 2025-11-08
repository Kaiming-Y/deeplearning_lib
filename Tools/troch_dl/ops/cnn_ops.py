# torch_dl/cnn_ops.py

import torch
import torch.nn.functional as F

# ===== 封装 conv2d =====

def conv2d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """
    x:      (N, C_in, H, W)
    weight: (C_out, C_in/groups, kH, kW)
    bias:   (C_out,) or None
    """
    return F.conv2d(x, weight, bias=bias,
                    stride=stride, padding=padding,
                    dilation=dilation, groups=groups)


# ===== MaxPool / AvgPool / GlobalAvgPool =====

def maxpool2d(x, kernel_size, stride=None, padding=0):
    return F.max_pool2d(x, kernel_size, stride=stride, padding=padding)


def avgpool2d(x, kernel_size, stride=None, padding=0):
    return F.avg_pool2d(x, kernel_size, stride=stride, padding=padding)


def global_avg_pool2d(x):
    """
    x: (N, C, H, W) -> (N, C)
    """
    return x.mean(dim=(2, 3))


# ===== Flatten =====

def flatten_nchw(x):
    """
    (N, C, H, W) -> (N, C*H*W)
    """
    return x.view(x.size(0), -1)
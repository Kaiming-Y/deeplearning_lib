import torch
import torch.nn as nn
import math

def xavier_uniform_(tensor, gain=1.0):
    if tensor is not None:
        nn.init.xavier_uniform_(tensor, gain=gain)
    return tensor


def xavier_normal_(tensor, gain=1.0):
    if tensor is not None:
        nn.init.xavier_normal_(tensor, gain=gain)
    return tensor


def kaiming_uniform_(tensor, a=0.0, mode="fan_in", nonlinearity="leaky_relu"):
    if tensor is not None:
        nn.init.kaiming_uniform_(tensor, a=a, mode=mode, nonlinearity=nonlinearity)
    return tensor


def kaiming_normal_(tensor, a=0.0, mode="fan_in", nonlinearity="leaky_relu"):
    if tensor is not None:
        nn.init.kaiming_normal_(tensor, a=a, mode=mode, nonlinearity=nonlinearity)
    return tensor


def init_linear_layer(m, init_type="xavier_uniform"):
    if isinstance(m, nn.Linear):
        if init_type == "xavier_uniform":
            nn.init.xavier_uniform_(m.weight)
        elif init_type == "xavier_normal":
            nn.init.xavier_normal_(m.weight)
        elif init_type == "kaiming_uniform":
            nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
        elif init_type == "kaiming_normal":
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        else:
            # default
            nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def init_embedding_layer(m):
    if isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)


def init_transformer_layer(m):
    """
    可在 Transformer 模型构建后调用: model.apply(init_transformer_layer)
    """
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
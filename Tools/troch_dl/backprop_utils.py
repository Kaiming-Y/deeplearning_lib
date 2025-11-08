import torch
import torch.nn.functional as F

# --------- softmax + cross entropy ---------

def softmax_cross_entropy_forward(logits: torch.Tensor,
                                  targets: torch.Tensor):
    """
    logits: (N, C)
    targets: (N,) long 或 (N, C) one-hot
    返回: (loss_scalar, probs)
    """
    if targets.dim() == 1:
        # 直接用 F.cross_entropy
        loss = F.cross_entropy(logits, targets, reduction="mean")
        probs = F.softmax(logits, dim=1)
    else:
        # 手写 CE(p, y)
        probs = F.softmax(logits, dim=1)
        loss = -(targets * torch.log(probs + 1e-12)).sum(dim=1).mean()
    return loss, probs


def softmax_cross_entropy_backward(probs: torch.Tensor,
                                   targets: torch.Tensor):
    """
    dL/dlogits = (p - y) / N
    probs: (N, C)
    targets: (N,) long 或 (N, C) one-hot
    返回: dlogits: (N, C)
    """
    N, C = probs.shape
    if targets.dim() == 1:
        y = torch.zeros_like(probs)
        y[torch.arange(N), targets] = 1.0
    else:
        y = targets
    dlogits = (probs - y) / N
    return dlogits


# --------- sigmoid + binary cross entropy ---------

def sigmoid_binary_ce_forward(logits: torch.Tensor, targets: torch.Tensor):
    """
    logits: (N,)
    targets: (N,) in {0,1} 或 float
    返回: (loss_scalar, probs)
    """
    targets = targets.float()
    probs = torch.sigmoid(logits)
    loss = F.binary_cross_entropy(probs, targets, reduction="mean")
    return loss, probs


def sigmoid_binary_ce_backward(probs: torch.Tensor, targets: torch.Tensor):
    """
    dL/dlogits = (p - y) / N
    probs: (N,)
    targets: (N,)
    """
    targets = targets.float()
    N = probs.shape[0]
    return (probs - targets) / N
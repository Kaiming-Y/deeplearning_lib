import torch
import torch.nn.functional as F

# ========== 回归类损失 ==========

def mse_loss(pred, target, reduction="mean"):
    return F.mse_loss(pred, target, reduction=reduction)


def mae_loss(pred, target, reduction="mean"):
    return F.l1_loss(pred, target, reduction=reduction)


# ========== 分类类损失（手写 + 封装） ==========

def cross_entropy_from_logits(logits, targets, reduction="mean"):
    """
    直接用 F.cross_entropy
    logits: (N, C)
    targets: (N,) long
    """
    return F.cross_entropy(logits, targets, reduction=reduction)


def cross_entropy_from_probs(probs, targets, eps=1e-12, reduction="mean"):
    """
    手写 CE(p, y)
    probs: (N, C)
    targets: (N,) or one-hot (N, C)
    """
    probs = torch.clamp(probs, eps, 1 - eps)
    if targets.dim() == 1:
        loss = -torch.log(probs[torch.arange(len(targets)), targets])
    else:
        loss = -(targets * torch.log(probs)).sum(dim=1)
    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    else:
        return loss


def binary_cross_entropy(p, y, eps=1e-12, reduction="mean"):
    """
    p: prob in [0,1]
    y: 0/1
    """
    p = torch.clamp(p, eps, 1 - eps)
    loss = -(y * torch.log(p) + (1 - y) * torch.log(1 - p))
    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    else:
        return loss


def binary_cross_entropy_with_logits(logits, y, reduction="mean"):
    """
    手写 BCEWithLogits:
    l(x, y) = max(x,0) - x*y + log(1+exp(-|x|))
    """
    x = logits
    y = y.float()
    max_x = torch.clamp(x, min=0)
    loss = max_x - x * y + torch.log1p(torch.exp(-torch.abs(x)))
    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    else:
        return loss


# ========== hinge / SVM ==========

def multiclass_hinge_loss(scores, targets, delta=1.0, reduction="mean"):
    """
    Crammer-Singer hinge loss.
    scores: (N, C)
    targets: (N,) long
    """
    N, C = scores.shape
    correct_scores = scores[torch.arange(N), targets].view(N, 1)
    margins = torch.clamp(scores - correct_scores + delta, min=0.0)
    margins[torch.arange(N), targets] = 0
    loss = margins.sum()
    if reduction == "mean":
        loss = loss / N
    return loss


# ========== KL 散度 ==========

def kl_divergence(p_log_prob, q_log_prob, reduction="mean"):
    """
    输入为 log p, log q
    KL(p||q) = sum p * (log p - log q)
    """
    p = p_log_prob.exp()
    kl = (p * (p_log_prob - q_log_prob)).sum(dim=-1)
    if reduction == "mean":
        return kl.mean()
    elif reduction == "sum":
        return kl.sum()
    else:
        return kl
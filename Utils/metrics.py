import torch

@torch.no_grad()
def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    分类准确率: (B,C) logits vs (B,) targets
    """
    preds = logits.argmax(dim=-1)
    return (preds == targets).float().mean().item()

def token_accuracy(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100) -> float:
    """
    序列标注 / 语言模型 token-level accuracy
    logits: (..., C)
    targets: (...)
    """
    num_classes = logits.size(-1)
    logits_flat = logits.reshape(-1, num_classes)
    targets_flat = targets.reshape(-1)

    mask = targets_flat != ignore_index
    if mask.sum() == 0:
        return 0.0

    preds = logits_flat.argmax(dim=-1)
    correct = (preds[mask] == targets_flat[mask]).float().sum().item()
    total = mask.sum().item()
    return correct / total

def perplexity(loss: torch.Tensor) -> float:
    """
    语言模型常用 metric: PPL = exp(loss)
    loss: 标量张量
    """
    return torch.exp(loss).item()
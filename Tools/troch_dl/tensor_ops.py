import torch
import math

def flatten(x: torch.Tensor):
    """
    将 batch 维之外全部拉平: (N, C, H, W) -> (N, C*H*W)
    """
    return x.view(x.size(0), -1)


def one_hot(labels: torch.Tensor, num_classes: int):
    """
    labels: (N,) long
    返回: (N, num_classes) float
    """
    return torch.nn.functional.one_hot(labels, num_classes=num_classes).float()


def batch_iterator(X, y=None, batch_size=32, shuffle=True):
    """
    通用 batch 迭代器：X 可以是 Tensor 或 tuple/list of Tensors
    """
    if torch.is_tensor(X):
        N = X.size(0)
    else:
        # 假设 X 是 list/tuple of tensors
        N = X[0].size(0)
    indices = torch.arange(N)
    if shuffle:
        indices = indices[torch.randperm(N)]

    for start in range(0, N, batch_size):
        end = start + batch_size
        idx = indices[start:end]
        if y is None:
            if torch.is_tensor(X):
                yield X[idx]
            else:
                yield [x[idx] for x in X]
        else:
            if torch.is_tensor(X):
                yield X[idx], y[idx]
            else:
                yield [x[idx] for x in X], y[idx]


def pad_sequence_to_max_len(sequences, padding_value=0):
    """
    sequences: list[Tensor] (L_i, D)
    返回: padded (B, L_max, D), lengths
    """
    from torch.nn.utils.rnn import pad_sequence
    lengths = torch.tensor([seq.size(0) for seq in sequences], dtype=torch.long)
    padded = pad_sequence(sequences, batch_first=True, padding_value=padding_value)
    return padded, lengths


def get_linear_lr(step, total_steps, initial_lr, final_lr=0.0):
    """
    简单线性 lr schedule。
    """
    step = min(max(step, 0), total_steps)
    alpha = step / total_steps
    return (1 - alpha) * initial_lr + alpha * final_lr
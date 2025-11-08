import torch
import torch.nn.functional as F

def logits_to_probs(logits: torch.Tensor, temperature: float = 1.0):
    """
    logits: (..., V)
    temperature: >0
    """
    if temperature != 1.0:
        logits = logits / max(temperature, 1e-8)
    return F.softmax(logits, dim=-1)


def sample_categorical(probs: torch.Tensor):
    """
    probs: (..., V)
    在最后一维上按概率采样，返回 int Tensor（shape = probs.shape[:-1]）
    """
    V = probs.size(-1)
    flat = probs.view(-1, V)
    indices = torch.multinomial(flat, num_samples=1, replacement=True)
    return indices.view(*probs.shape[:-1])


def top_k_filter(logits: torch.Tensor, k: int):
    """
    保留 top-k，其它 logits 设为 -inf
    """
    if k <= 0 or k >= logits.size(-1):
        return logits
    values, indices = torch.topk(logits, k, dim=-1)
    min_values = values[..., -1, None]  # kth largest threshold
    mask = logits < min_values
    logits_filtered = logits.masked_fill(mask, float("-1e9"))
    return logits_filtered


def top_p_filter(logits: torch.Tensor, p: float = 0.9):
    """
    nucleus sampling: 保留累积概率 >= p 的最小集合
    logits: (..., V)
    返回过滤后的 logits（非选区接近 -inf）
    """
    # 转为 prob
    probs = F.softmax(logits, dim=-1)

    # 降序排序
    sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)

    # mask 掉 cumulative > p 的部分（至少保留一个）
    cutoff = cum_probs > p
    cutoff[..., 0] = False

    sorted_probs_filtered = sorted_probs.masked_fill(cutoff, 0.0)
    probs_filtered = torch.zeros_like(probs)
    probs_filtered.scatter_(-1, sorted_indices, sorted_probs_filtered)

    # 重新归一化
    probs_filtered = probs_filtered / (probs_filtered.sum(dim=-1, keepdim=True) + 1e-12)
    # 转回 logits（可选）
    logits_new = torch.log(probs_filtered + 1e-12)
    return logits_new
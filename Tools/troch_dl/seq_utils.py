# torch_dl/seq_utils.py

import torch
from typing import List, Tuple


def pad_sequences(
    seqs: List[torch.Tensor],
    pad_value: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    类似 keras 的 pad_sequences。
    seqs: list of 1D LongTensor / int list
    返回:
      padded: (N, L_max) LongTensor
      lengths: (N,) LongTensor
    """
    if len(seqs) == 0:
        return torch.empty(0, 0, dtype=torch.long), torch.empty(0, dtype=torch.long)

    # 确保全都是 LongTensor
    tensor_seqs = []
    for s in seqs:
        if isinstance(s, torch.Tensor):
            tensor_seqs.append(s.long())
        else:
            tensor_seqs.append(torch.tensor(s, dtype=torch.long))

    lengths = torch.tensor([len(s) for s in tensor_seqs], dtype=torch.long)
    max_len = int(lengths.max().item())
    N = len(tensor_seqs)

    padded = torch.full((N, max_len), pad_value, dtype=torch.long)
    for i, s in enumerate(tensor_seqs):
        L = len(s)
        padded[i, :L] = s

    return padded, lengths


def make_padding_mask(
    lengths: torch.Tensor,
    max_len: int = None,
) -> torch.Tensor:
    """
    lengths: (N,) 每个序列真实长度
    返回: mask: (N, L) bool，True 表示 padding 位置（需要 mask）
    """
    if max_len is None:
        max_len = int(lengths.max().item())
    N = lengths.size(0)
    idx = torch.arange(max_len, device=lengths.device).unsqueeze(0)  # (1,L)
    mask = idx >= lengths.unsqueeze(1)  # (N,L)
    return mask


def make_attention_padding_mask(
    lengths: torch.Tensor,
    max_len: int = None,
) -> torch.Tensor:
    """
    返回适合 attention 使用的 mask: (N, 1, 1, L)，
    其中 1 表示 keep，0 表示 mask（为了和 transformer_ops 那边一致）。
    """
    pad_mask = make_padding_mask(lengths, max_len=max_len)  # (N,L) True=pad
    attn_mask = (~pad_mask).float()  # True->1, False->0
    return attn_mask.unsqueeze(1).unsqueeze(1)  # (N,1,1,L)


def make_causal_mask(
    seq_len: int,
    device=None,
) -> torch.Tensor:
    """
    返回因果 mask: (1,1,L,L)，
    1 表示可以看，0 表示被 mask（上三角）。
    """
    if device is None:
        device = "cpu"
    idx = torch.arange(seq_len, device=device)
    # 下三角为 True：允许；上三角为 False：不允许
    mask = idx.unsqueeze(0) >= idx.unsqueeze(1)  # (L,L)，下三角 True
    return mask.float().unsqueeze(0).unsqueeze(0)  # (1,1,L,L)


def shift_right(
    y: torch.Tensor,
    bos_id: int,
) -> torch.Tensor:
    """
    典型 decoder 输入生成：把目标序列整体右移一位，开头补 bos。
    y: (N, L) LongTensor
    返回: decoder_input: (N, L) LongTensor
    """
    N, L = y.shape
    bos = torch.full((N, 1), bos_id, dtype=y.dtype, device=y.device)
    # 去掉最后一个 token
    shifted = torch.cat([bos, y[:, :-1]], dim=1)
    return shifted


def teacher_forcing_inputs_targets(
    tgt: torch.Tensor,
    bos_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    给 decoder 做 teacher forcing 时，常用的输入/输出对。
    tgt: (N, L) 目标序列（包括 <eos>）
    返回:
      decoder_input: (N, L)  = shift_right(tgt, bos_id)
      decoder_target: (N, L) = tgt
    """
    decoder_input = shift_right(tgt, bos_id)
    decoder_target = tgt
    return decoder_input, decoder_target
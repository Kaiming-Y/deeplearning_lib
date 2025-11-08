import re
from collections import Counter
from typing import List, Dict, Tuple, Iterable
import torch


def simple_tokenize(text: str) -> List[str]:
    """
    非严格 tokenizer：按空白和标点粗略切分。
    """
    text = text.lower().strip()
    tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    return tokens


def build_vocab(
    texts: Iterable[str],
    min_freq: int = 1,
    specials: Tuple[str, ...] = ("<pad>", "<unk>", "<bos>", "<eos>"),
) -> Tuple[Dict[str, int], List[str]]:
    """
    根据一组文本构建词表。
    返回: (stoi, itos)
    """
    counter = Counter()
    for t in texts:
        counter.update(simple_tokenize(t))

    itos = list(specials)
    for token, freq in counter.items():
        if freq >= min_freq and token not in specials:
            itos.append(token)

    stoi = {tok: i for i, tok in enumerate(itos)}
    return stoi, itos


def encode(
    text: str,
    stoi: Dict[str, int],
    add_bos: bool = False,
    add_eos: bool = False,
    bos_token: str = "<bos>",
    eos_token: str = "<eos>",
    unk_token: str = "<unk>",
) -> List[int]:
    """
    将字符串转为 token id 列表（Python list[int]）。
    """
    tokens = simple_tokenize(text)
    ids: List[int] = []
    if add_bos and bos_token in stoi:
        ids.append(stoi[bos_token])
    for tok in tokens:
        ids.append(stoi.get(tok, stoi.get(unk_token, 0)))
    if add_eos and eos_token in stoi:
        ids.append(stoi[eos_token])
    return ids


def encode_to_tensor(
    text: str,
    stoi: Dict[str, int],
    device=None,
    **encode_kwargs,
) -> torch.Tensor:
    """
    直接把一个句子编码为 1D LongTensor。
    encode_kwargs 会传给 encode（如 add_bos/add_eos）。
    """
    ids = encode(text, stoi, **encode_kwargs)
    if device is None:
        return torch.tensor(ids, dtype=torch.long)
    else:
        return torch.tensor(ids, dtype=torch.long, device=device)


def decode(
    ids: List[int],
    itos: List[str],
    skip_special: bool = True,
    special_tokens: Tuple[str, ...] = ("<pad>", "<unk>", "<bos>", "<eos>"),
) -> str:
    """
    将 token id 列表转回字符串。
    """
    tokens: List[str] = []
    for i in ids:
        if i < 0 or i >= len(itos):
            continue
        tok = itos[i]
        if skip_special and tok in special_tokens:
            continue
        tokens.append(tok)
    return " ".join(tokens)


def decode_from_tensor(
    t: torch.Tensor,
    itos: List[str],
    **decode_kwargs,
) -> str:
    """
    从 1D LongTensor 解码为字符串。
    """
    ids = t.detach().cpu().tolist()
    return decode(ids, itos, **decode_kwargs)


def format_fewshot_prompt(
    examples: List[Tuple[str, str]],
    query: str,
    task_desc: str = None,
    input_prefix: str = "Input:",
    output_prefix: str = "Output:",
    sep: str = "\n\n",
) -> str:
    """
    构造 few-shot prompt:
    examples: list of (input_text, output_text)
    query: 当前需要模型回答的 Input
    task_desc: 可选的任务说明
    """
    parts: List[str] = []
    if task_desc is not None:
        parts.append(task_desc.strip())

    for x, y in examples:
        block = f"{input_prefix} {x}\n{output_prefix} {y}"
        parts.append(block)

    parts.append(f"{input_prefix} {query}\n{output_prefix} ")

    prompt = sep.join(parts)
    return prompt
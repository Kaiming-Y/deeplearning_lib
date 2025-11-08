# numpy_dl/text_utils.py

import re
from collections import Counter


def simple_tokenize(text):
    """
    非严格 tokenizer：按空白和标点粗略切分。
    够用就行，不追求 NLP 库级别精度。
    """
    text = text.lower().strip()
    # 用空白 + 标点切分
    tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    return tokens


def build_vocab(texts, min_freq=1,
                specials=("<pad>", "<unk>", "<bos>", "<eos>")):
    """
    texts: list of str
    返回: stoi, itos （dict 和 list）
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


def encode(text, stoi, add_bos=False, add_eos=False,
           bos_token="<bos>", eos_token="<eos>", unk_token="<unk>"):
    """
    将字符串转为 token id 列表。
    """
    tokens = simple_tokenize(text)
    ids = []
    if add_bos and bos_token in stoi:
        ids.append(stoi[bos_token])
    for tok in tokens:
        ids.append(stoi.get(tok, stoi.get(unk_token, 0)))
    if add_eos and eos_token in stoi:
        ids.append(stoi[eos_token])
    return ids


def decode(ids, itos, skip_special=True,
           special_tokens=("<pad>", "<unk>", "<bos>", "<eos>")):
    """
    将 token id 列表转回字符串。
    """
    tokens = []
    for i in ids:
        if i < 0 or i >= len(itos):
            continue
        tok = itos[i]
        if skip_special and tok in special_tokens:
            continue
        tokens.append(tok)
    return " ".join(tokens)


def format_fewshot_prompt(examples, query, task_desc=None,
                          input_prefix="Input:",
                          output_prefix="Output:",
                          sep="\n\n"):
    """
    构造 few-shot prompt:
    examples: list of (x, y)
    query: str，表示当前要预测的 input
    task_desc: 可选的任务描述 string
    """
    parts = []
    if task_desc is not None:
        parts.append(task_desc.strip())

    for x, y in examples:
        block = f"{input_prefix} {x}\n{output_prefix} {y}"
        parts.append(block)

    # 最后一个只给 Input，不给答案
    parts.append(f"{input_prefix} {query}\n{output_prefix} ")

    prompt = sep.join(parts)
    return prompt
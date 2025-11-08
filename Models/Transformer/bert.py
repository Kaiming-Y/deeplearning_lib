import math
import torch
from torch import nn
import torch.nn.functional as F

from model import (
    MultiHeadAttention,
    PositionwiseFeedForward,
    TransformerEncoderBlock,
)


def masked_softmax(scores, mask=None, dim=-1):
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    return F.softmax(scores, dim=dim)


# ============================================================
# BERT: Embeddings + Encoder + Pooler
# ============================================================

class BertEmbeddings(nn.Module):
    """
    BERT Embeddings = token + segment(type) + position + LayerNorm + Dropout

    input_ids:      (B, L)
    token_type_ids: (B, L) 句子类型 id (0/1)
    """

    def __init__(self, vocab_size, type_vocab_size=2,
                 d_model=768, max_len=512, dropout=0.1, padding_idx=0):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.token_type_embeddings = nn.Embedding(type_vocab_size, d_model)
        self.position_embeddings = nn.Embedding(max_len, d_model)

        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.padding_idx = padding_idx
        self.max_len = max_len

    def forward(self, input_ids, token_type_ids=None):
        """
        input_ids: (B,L)
        token_type_ids: (B,L) or None
        """
        B, L = input_ids.shape
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)

        # 位置 id: 0..L-1
        position_ids = torch.arange(L, device=input_ids.device).unsqueeze(0)  # (1,L)
        position_ids = position_ids.expand(B, L)  # (B,L)

        word_emb = self.word_embeddings(input_ids)
        type_emb = self.token_type_embeddings(token_type_ids)
        pos_emb = self.position_embeddings(position_ids)

        x = word_emb + type_emb + pos_emb
        x = self.layer_norm(x)
        x = self.dropout(x)
        return x


class BertModel(nn.Module):
    """
    Encoder-only Transformer (BERT 风格，只做 encoder，不做 decoder)
    """

    def __init__(
        self,
        vocab_size,
        d_model=768,
        num_layers=12,
        num_heads=12,
        d_ff=3072,
        max_len=512,
        dropout=0.1,
        padding_idx=0,
        type_vocab_size=2,
    ):
        super().__init__()
        self.embeddings = BertEmbeddings(
            vocab_size=vocab_size,
            type_vocab_size=type_vocab_size,
            d_model=d_model,
            max_len=max_len,
            dropout=dropout,
            padding_idx=padding_idx,
        )
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        # BERT Pooler: 取 CLS 向量过一层全连接 + tanh
        self.pooler = nn.Linear(d_model, d_model)
        self.pooler_activation = nn.Tanh()

        self.padding_idx = padding_idx

    def make_attention_mask(self, input_ids):
        """
        input_ids: (B,L)
        return: (B,1,1,L)
        1 表示可见，0 表示 padding
        """
        return (input_ids != self.padding_idx).unsqueeze(1).unsqueeze(2)

    def forward(self, input_ids, token_type_ids=None):
        """
        input_ids: (B,L)
        token_type_ids: (B,L) or None

        return:
          sequence_output: (B,L,d_model)
          pooled_output:   (B,d_model)  (等价于 BERT 的 [CLS] pooler_output)
        """
        B, L = input_ids.shape
        attention_mask = self.make_attention_mask(input_ids)  # (B,1,1,L)

        x = self.embeddings(input_ids, token_type_ids)        # (B,L,d_model)
        all_attn = []

        for layer in self.layers:
            x, attn = layer(x, attention_mask)
            all_attn.append(attn)

        sequence_output = self.norm(x)                        # (B,L,d_model)

        # 取 CLS (通常 input_ids[0] = [CLS])
        cls_output = sequence_output[:, 0, :]                 # (B,d_model)
        pooled_output = self.pooler_activation(self.pooler(cls_output))  # (B,d_model)

        return sequence_output, pooled_output, all_attn


# ============================================================
# 2. BERT 下游任务头：Masked LM & Classification
# ============================================================

class BertForMaskedLM(nn.Module):
    """
    Masked Language Modeling:
      - 底座: BertModel
      - 头:   Linear(d_model -> vocab_size)，权重 tie 到 word_embeddings
    """

    def __init__(self, bert: BertModel, vocab_size: int):
        super().__init__()
        self.bert = bert
        d_model = bert.embeddings.word_embeddings.embedding_dim
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # 权重共享 (weight tying)
        self.lm_head.weight = self.bert.embeddings.word_embeddings.weight

    def forward(self, input_ids, token_type_ids=None):
        sequence_output, pooled_output, attn = self.bert(input_ids, token_type_ids)
        logits = self.lm_head(sequence_output)  # (B,L,V)
        return logits, sequence_output, pooled_output


class BertForSequenceClassification(nn.Module):
    """
    文本分类：
      - 使用 BERT 的 pooled_output (CLS) 作为句向量
      - 做一个全连接分类
    """

    def __init__(self, bert: BertModel, num_classes: int):
        super().__init__()
        self.bert = bert
        d_model = bert.embeddings.word_embeddings.embedding_dim
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids, token_type_ids=None):
        seq_output, pooled_output, attn = self.bert(input_ids, token_type_ids)
        logits = self.classifier(pooled_output)  # (B,num_classes)
        return logits, pooled_output



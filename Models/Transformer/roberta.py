import math
import torch
from torch import nn
import torch.nn.functional as F

from model import (
    MultiHeadAttention,
    PositionwiseFeedForward,
    TransformerEncoderBlock,
)


# ============================================================
# RoBERTa: basically BERT without token_type embeddings
# ============================================================

class RobertaEmbeddings(nn.Module):
    """
    RoBERTa Embeddings:
      - 只用 token + position + LayerNorm + Dropout
      - 没有 token_type (segment) embedding
    """

    def __init__(self, vocab_size, d_model=768,
                 max_len=512, dropout=0.1, padding_idx=1):
        """
        注意：RoBERTa 原论文里 padding_idx=1，<s>=0，</s>=2，
        你可以自己设，这里默认 padding_idx=1。
        """
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.position_embeddings = nn.Embedding(max_len, d_model)

        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.max_len = max_len
        self.padding_idx = padding_idx

    def forward(self, input_ids):
        B, L = input_ids.shape
        pos_ids = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, L)

        word_emb = self.word_embeddings(input_ids)
        pos_emb = self.position_embeddings(pos_ids)

        x = word_emb + pos_emb
        x = self.layer_norm(x)
        x = self.dropout(x)
        return x


class RobertaModel(nn.Module):
    """
    RoBERTa: encoder-only transformer, 和 BERT 很像，
    主要区别是:
      - 没有 token_type embedding
      - 预训练细节不同（这里不考虑）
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
        padding_idx=1,
    ):
        super().__init__()
        self.embeddings = RobertaEmbeddings(
            vocab_size=vocab_size,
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

        self.pooler = nn.Linear(d_model, d_model)
        self.pooler_activation = nn.Tanh()

        self.padding_idx = padding_idx

    def make_attention_mask(self, input_ids):
        return (input_ids != self.padding_idx).unsqueeze(1).unsqueeze(2)

    def forward(self, input_ids):
        """
        input_ids: (B,L)
        return:
          sequence_output: (B,L,d_model)
          pooled_output:   (B,d_model)
        """
        attn_mask = self.make_attention_mask(input_ids)   # (B,1,1,L)
        x = self.embeddings(input_ids)                    # (B,L,d_model)

        all_attn = []
        for layer in self.layers:
            x, attn = layer(x, attn_mask)
            all_attn.append(attn)

        sequence_output = self.norm(x)
        cls_output = sequence_output[:, 0, :]
        pooled_output = self.pooler_activation(self.pooler(cls_output))
        return sequence_output, pooled_output, all_attn
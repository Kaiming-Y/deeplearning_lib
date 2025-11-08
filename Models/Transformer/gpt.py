import math
import torch
from torch import nn
import torch.nn.functional as F

from model import (
    MultiHeadAttention,
    PositionwiseFeedForward,
    TransformerEncoderBlock,
)


def make_causal_mask(seq_len, device):
    """
    下三角 mask，用于 GPT / decoder masked self-attn
    return: (1, 1, L, L) bool
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
    return mask.unsqueeze(0).unsqueeze(0)  # (1,1,L,L)

# ============================================================
# GPT: decoder-only Transformer LM
# ============================================================

class GPTBlock(nn.Module):
    """
    GPT Block (decoder-only, masked self-attention + FFN):

      x -> LN -> masked MHA -> +x -> LN -> FFN -> + (x+MHA)
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        """
        x: (B,L,d_model)
        attn_mask: (B,1,L,L) or (1,1,L,L)
        """
        # masked self-attn
        x_norm = self.ln1(x)
        attn_out, attn = self.self_attn(x_norm, x_norm, x_norm, attn_mask)
        x = x + self.dropout(attn_out)

        # FFN
        x_norm = self.ln2(x)
        ffn_out = self.ffn(x_norm)
        x = x + self.dropout(ffn_out)
        return x, attn


class GPTModel(nn.Module):
    """
    简化版 GPT：

      - 仅 decoder block 堆叠
      - 输入: token_ids
      - 输出: 每个位置的下一 token logits，用于 LM 训练 & 文本生成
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
        padding_idx=0,  # 虽然 GPT 一般不强依赖 padding，但加上不碍事
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        self.padding_idx = padding_idx

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.pos_emb = nn.Embedding(max_len, d_model)

        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            GPTBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # 权重 tie
        self.lm_head.weight = self.token_emb.weight

    def forward(self, input_ids):
        """
        input_ids: (B,L)
        return:
          logits: (B,L,vocab_size)
        """
        B, L = input_ids.shape
        device = input_ids.device

        # token + pos embedding
        pos_ids = torch.arange(L, device=device).unsqueeze(0).expand(B, L)  # (B,L)
        x = self.token_emb(input_ids) + self.pos_emb(pos_ids)               # (B,L,d)

        x = self.dropout(x)

        # causal mask + padding mask
        causal_mask = make_causal_mask(L, device=device)  # (1,1,L,L)
        if self.padding_idx is not None:
            pad_mask = (input_ids != self.padding_idx).unsqueeze(1).unsqueeze(2)  # (B,1,1,L)
            attn_mask = causal_mask & pad_mask  # (B,1,L,L)
        else:
            attn_mask = causal_mask.expand(B, -1, -1, -1)  # (B,1,L,L)

        all_attn = []
        for block in self.blocks:
            x, attn = block(x, attn_mask)
            all_attn.append(attn)

        x = self.ln_f(x)                    # (B,L,d_model)
        logits = self.lm_head(x)            # (B,L,V)
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        max_new_tokens=20,
        temperature: float = 1.0,
        sample: bool = False,
    ):
        """
        自回归生成：
          input_ids: (B,L_start)
        """
        self.eval()
        device = input_ids.device
        B = input_ids.size(0)
        cur_ids = input_ids

        for _ in range(max_new_tokens):
            logits = self.forward(cur_ids)                # (B,L_cur,V)
            logits_last = logits[:, -1, :] / max(temperature, 1e-8)
            probs = torch.softmax(logits_last, dim=-1)    # (B,V)

            if sample:
                next_ids = torch.multinomial(probs, num_samples=1)  # (B,1)
            else:
                next_ids = probs.argmax(dim=-1, keepdim=True)        # (B,1)

            cur_ids = torch.cat([cur_ids, next_ids], dim=1)         # (B,L+1)

        return cur_ids  # (B, L_start+max_new_tokens)

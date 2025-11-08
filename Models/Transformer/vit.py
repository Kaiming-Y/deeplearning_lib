# vit.py
import torch
from torch import nn
import math

from .model import TransformerEncoderBlock


# ============================================================
# 1. PatchEmbedding: 图像 -> patch 序列 -> 线性投影到 d_model
# ============================================================
class PatchEmbedding(nn.Module):
    """
    把图像切成不重叠 patch，并做线性映射：

      输入: images (B, C, H, W)
      过程:
        1. 划分成 (H/P) * (W/P) 个 patch，每个 patch 大小 P×P
        2. 每个 patch 展平成长度 (C * P * P) 的向量
        3. 过一层 Linear -> embed_dim (d_model)

      输出: patch_embeds (B, N, embed_dim)
        N = (H/P) * (W/P)
    """
    def __init__(self, img_size: int, patch_size: int,
                 in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        assert img_size % patch_size == 0, "img_size 必须能被 patch_size 整除"
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        num_patches_per_dim = img_size // patch_size
        self.num_patches = num_patches_per_dim * num_patches_per_dim
        self.patch_dim = in_channels * patch_size * patch_size

        # 线性投影：flatten patch -> d_model
        self.proj = nn.Linear(self.patch_dim, embed_dim)

    def forward(self, x):
        """
        x: (B, C, H, W)
        return:
          patch_embeds: (B, N, embed_dim)
        """
        B, C, H, W = x.shape
        P = self.patch_size
        assert H == self.img_size and W == self.img_size, "暂时假设方图，且大小固定"

        # 1) 划分 patch:
        #   (B,C,H,W) -> (B,C,Hp,P,Wp,P)
        Hp = H // P
        Wp = W // P
        x = x.view(B, C, Hp, P, Wp, P)  # (B,C,Hp,P,Wp,P)

        # 2) 调整维度，把 patch 索引放到一起:
        #   -> (B,Hp,Wp,P,P,C)
        x = x.permute(0, 2, 4, 3, 5, 1)  # (B,Hp,Wp,P,P,C)

        # 3) 展平每个 patch:
        #   (B,Hp,Wp,P,P,C) -> (B,Hp*Wp, P*P*C)
        x = x.reshape(B, Hp * Wp, P * P * C)  # (B,N,patch_dim)

        # 4) 线性投影到 embed_dim
        patch_embeds = self.proj(x)  # (B,N,embed_dim)
        return patch_embeds


# ============================================================
# 2. Vision Transformer (ViT) 分类模型
# ============================================================
class VisionTransformer(nn.Module):
    """
    ViT 分类模型（简化版）:

      - 不用 CNN backbone，直接把图像切 patch 后喂 Transformer
      - 可作为“图像版 TransformerEncoderClassifier”理解

      输入: images (B, C, H, W)
      输出: logits (B, num_classes)
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        num_classes: int = 1000,
        d_model: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        d_ff: int = 3072,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.d_model = d_model

        # 1) Patch embedding
        self.patch_embed = PatchEmbedding(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=d_model,
        )
        num_patches = self.patch_embed.num_patches

        # 2) [CLS] token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        # 3) 可训练位置编码（包含 cls）
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_patches, d_model))
        self.pos_drop = nn.Dropout(dropout)

        # 4) 多层 Transformer Encoder Block（复用你的实现）
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(d_model)

        # 5) 分类头
        self.head = nn.Linear(d_model, num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)

    def forward(self, images):
        """
        images: (B,C,H,W)
        return:
          logits: (B,num_classes)
        """
        B = images.size(0)

        # 1) 图像 -> patch embedding
        x = self.patch_embed(images)    # (B,N,d_model)

        # 2) 拼上 cls token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B,1,d_model)
        x = torch.cat([cls_tokens, x], dim=1)          # (B,1+N,d_model)

        # 3) 加位置编码
        x = x + self.pos_embed[:, : x.size(1), :]      # (B,1+N,d_model)
        x = self.pos_drop(x)

        # 4) 堆叠 Transformer Encoder Block（这里不需要 mask）
        attn_list = []
        for layer in self.layers:
            x, attn = layer(x, src_mask=None)          # (B,1+N,d_model)
            attn_list.append(attn)

        x = self.norm(x)                               # (B,1+N,d_model)

        # 5) 取 cls 位置做分类
        cls_out = x[:, 0, :]                           # (B,d_model)
        logits = self.head(cls_out)                    # (B,num_classes)
        return logits
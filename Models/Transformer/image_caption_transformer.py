# image_caption_transformer.py
import torch
from torch import nn
import math

from .model import TransformerDecoder, PositionalEncoding, cross_entropy_logits
from Optimizers.adam import Adam  # 你自己实现的 Adam 优化器


class SimpleCNNEncoder(nn.Module):
    """
    简单 CNN 编码器:
      输入: images (B, C, H, W)
      输出:
        feat_map: (B, C_out, H', W')
        feat_seq:(B, S, C_out),  S = H'*W'
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 256):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, out_channels, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)  # H,W /2

        self._init_weights()

    def _init_weights(self):
        for m in [self.conv1, self.conv2, self.conv3]:
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        x: (B,C,H,W)
        """
        x = torch.relu(self.conv1(x))  # (B,64,H,W)
        x = self.pool(x)               # (B,64,H/2,W/2)

        x = torch.relu(self.conv2(x))  # (B,128,H/2,W/2)
        x = self.pool(x)               # (B,128,H/4,W/4)

        x = torch.relu(self.conv3(x))  # (B,C_out,H/4,W/4)

        B, C, H, W = x.shape
        feat_map = x
        feat_seq = x.flatten(2).transpose(1, 2)  # (B, S, C), S = H*W
        return feat_map, feat_seq
    
    
class ImageCaptioningTransformerCNN(nn.Module):
    """
    Image Captioning with CNN + Transformer Decoder:

      images:    (B,C,H,W)
      captions_in: (B,T)  (以 <bos> 开头的 decoder 输入序列)

      流程:
        1. CNN: images -> feat_seq (B,S,C_cnn)
        2. 线性映射到 d_model -> img_emb (B,S,d_model)
        3. img_pos_encoding(img_emb)，作为 encoder memory
        4. TransformerDecoder(tgt_ids=captions_in, memory=img_emb, src_mask)
        5. output_proj(dec_out) -> logits (B,T,V)
    """

    def __init__(
        self,
        in_channels: int,
        cnn_out_channels: int,
        vocab_size: int,
        d_model: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        d_ff: int = 1024,
        max_img_patches: int = 256,
        max_tgt_len: int = 64,
        dropout: float = 0.1,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.padding_idx = padding_idx

        # CNN encoder
        self.cnn = SimpleCNNEncoder(
            in_channels=in_channels,
            out_channels=cnn_out_channels,
        )

        # 图像特征 -> d_model
        self.img_proj = nn.Linear(cnn_out_channels, d_model)
        # 给图像 patch 加 PE（绝对位置）
        self.img_pos_encoding = PositionalEncoding(
            d_model=d_model,
            max_len=max_img_patches,
            dropout=dropout,
        )

        # Transformer Decoder（和文本版一样）
        self.decoder = TransformerDecoder(
            vocab_size=vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            max_len=max_tgt_len,
            dropout=dropout,
            padding_idx=padding_idx,
        )

        # 输出投影到 vocab
        self.output_proj = nn.Linear(d_model, vocab_size)

    def encode_images(self, images):
        """
        images: (B,C,H,W)
        return:
          memory:   (B,S,d_model)
          src_mask: (B,1,1,S)  全 1（图像 patch 没有 padding）
        """
        feat_map, feat_seq = self.cnn(images)          # (B,S,C_cnn)
        img_emb = self.img_proj(feat_seq)              # (B,S,d_model)
        img_emb = self.img_pos_encoding(img_emb)       # (B,S,d_model)

        B, S, _ = img_emb.shape
        src_mask = torch.ones(B, 1, 1, S, device=images.device, dtype=torch.bool)
        return img_emb, src_mask

    def forward(self, images, captions_in):
        """
        images:     (B,C,H,W)
        captions_in:(B,T)  decoder 输入 (<bos> + y[:-1])

        return:
          logits: (B,T,V)
        """
        memory, src_mask = self.encode_images(images)               # (B,S,d_model), (B,1,1,S)
        dec_out, self_attn, cross_attn = self.decoder(
            captions_in, memory, src_mask
        )                                                           # (B,T,d_model)
        logits = self.output_proj(dec_out)                          # (B,T,V)
        return logits
    
    
def train_image_caption_transformer_cnn():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # toy 设置
    B = 32          # batch size
    C = 3           # 图像通道
    H = 64          # 图像高
    W = 64          # 图像宽

    T = 12          # caption 长度（不含 bos）
    vocab_size = 100
    bos_id = 0
    padding_idx = 0

    d_model = 256
    num_layers = 4
    num_heads = 4
    d_ff = 1024
    cnn_out_channels = 256

    model = ImageCaptioningTransformerCNN(
        in_channels=C,
        cnn_out_channels=cnn_out_channels,
        vocab_size=vocab_size,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        max_img_patches=H * W // (4 * 4),  # roughly H/4*W/4
        max_tgt_len=T,
        dropout=0.1,
        padding_idx=padding_idx,
    ).to(device)

    optimizer = Adam(lr=1e-3)

    num_epochs = 10
    num_batches = 50

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0

        for _ in range(num_batches):
            # 随机图像 & 随机 caption（toy）
            images = torch.randn(B, C, H, W, device=device)

            tgt_tokens = torch.randint(
                low=1, high=vocab_size,
                size=(B, T),
                device=device,
                dtype=torch.long,
            )

            # decoder 输入：<bos> + y[:-1]
            captions_in = torch.zeros(B, T, dtype=torch.long, device=device)
            captions_in[:, 0] = bos_id
            captions_in[:, 1:] = tgt_tokens[:, :-1]

            logits = model(images, captions_in)    # (B,T,V)
            loss = cross_entropy_logits(logits, tgt_tokens)

            model.zero_grad()
            loss.backward()
            optimizer.step(model.parameters())

            total_loss += loss.item()

        avg_loss = total_loss / num_batches
        print(f"[ImgCaption Transformer+Cnn] Epoch {epoch:02d} | loss={avg_loss:.4f}")


if __name__ == "__main__":
    train_image_caption_transformer_cnn()

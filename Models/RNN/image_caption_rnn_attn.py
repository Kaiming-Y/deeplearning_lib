import math
import torch
from torch import nn


# ============================================================
# 1. 手搓多层 RNNBlock（和你 rnn_models 里的风格一致）
# ============================================================
class RNNBlock(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        batch_first: bool = True,
        dropout: float = 0.0,
    ):
        """
        h_t = tanh(x_t W_ih + h_{t-1} W_hh + b_ih + b_hh)

        input:
          if batch_first: (B, T, D)
          else:           (T, B, D)
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.batch_first = batch_first

        self.W_ih = nn.ParameterList()
        self.W_hh = nn.ParameterList()
        self.b_ih = nn.ParameterList()
        self.b_hh = nn.ParameterList()

        for layer in range(num_layers):
            in_dim = input_size if layer == 0 else hidden_size
            self.W_ih.append(nn.Parameter(torch.empty(in_dim, hidden_size)))
            self.W_hh.append(nn.Parameter(torch.empty(hidden_size, hidden_size)))
            self.b_ih.append(nn.Parameter(torch.zeros(hidden_size)))
            self.b_hh.append(nn.Parameter(torch.zeros(hidden_size)))

        self.dropout = nn.Dropout(dropout) if dropout > 0 and num_layers > 1 else None
        self.reset_parameters()

    def reset_parameters(self):
        for l in range(self.num_layers):
            nn.init.kaiming_uniform_(self.W_ih[l], a=math.sqrt(5))
            nn.init.orthogonal_(self.W_hh[l])
            nn.init.zeros_(self.b_ih[l])
            nn.init.zeros_(self.b_hh[l])

    def forward(self, x, hidden=None):
        """
        x: (B,T,D) or (T,B,D)
        hidden: None or (num_layers, B, H)
        return:
          output: same time shape as x, last dim = H
          h_n:    (num_layers, B, H)
        """
        if self.batch_first:
            B, T, _ = x.size()
            x_seq = x.transpose(0, 1)  # (T,B,D)
        else:
            T, B, _ = x.size()
            x_seq = x                   # (T,B,D)

        if hidden is None:
            h_prev = [x.new_zeros(B, self.hidden_size) for _ in range(self.num_layers)]
        else:
            if isinstance(hidden, torch.Tensor):
                h_prev = [hidden[l] for l in range(self.num_layers)]
            else:
                h_prev = hidden

        h_next_layers = []
        out_seq = x_seq

        for l in range(self.num_layers):
            Wih = self.W_ih[l]
            Whh = self.W_hh[l]
            bih = self.b_ih[l]
            bhh = self.b_hh[l]

            h_t = h_prev[l]
            outs_l = []
            for t in range(T):
                x_t = out_seq[t]  # (B,in_dim)
                h_t = torch.tanh(x_t @ Wih + bih + h_t @ Whh + bhh)
                outs_l.append(h_t)
            out_seq = torch.stack(outs_l, dim=0)  # (T,B,H)

            if self.dropout is not None and l < self.num_layers - 1:
                out_seq = self.dropout(out_seq)

            h_next_layers.append(h_t)

        if self.batch_first:
            output = out_seq.transpose(0, 1)  # (B,T,H)
        else:
            output = out_seq                  # (T,B,H)

        h_n = torch.stack(h_next_layers, dim=0)  # (num_layers,B,H)
        return output, h_n


# ============================================================
# 2. DotAttention（Luong dot）
# ============================================================
class DotAttention(nn.Module):
    """
    score(h_t, h_s) = h_t^T h_s
    α_t = softmax(score_t)
    context_t = Σ_s α_t,s * h_s
    """

    def __init__(self):
        super().__init__()

    def forward(self, dec_hidden, enc_outputs, src_mask=None):
        """
        dec_hidden:  (B,H) 当前 decoder hidden
        enc_outputs:(B,S,H) encoder 所有位置特征 (S = num_regions)
        src_mask:   (B,S)  1=valid, 0=pad (这里可以 None)

        return:
          context:     (B,H)
          attn_weights:(B,S)
        """
        # (B,S,H) @ (B,H,1) -> (B,S,1) -> (B,S)
        scores = torch.bmm(enc_outputs, dec_hidden.unsqueeze(2)).squeeze(2)  # (B,S)

        if src_mask is not None:
            scores = scores.masked_fill(src_mask == 0, float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1)        # (B,S)
        context = torch.bmm(attn_weights.unsqueeze(1),      # (B,1,S)
                            enc_outputs                     # (B,S,H)
                            ).squeeze(1)                    # (B,H)
        return context, attn_weights


# ============================================================
# 3. ImageCaptioningRNNWithAttention
#    Encoder:  输入图像特征 (B,S,F) → 线性投到 H 维 → enc_outputs
#    Decoder:  RNNBlock + Attention + 线性输出 vocab
# ============================================================
class ImageCaptioningRNNWithAttention(nn.Module):
    def __init__(
        self,
        feature_dim: int,   # 图像特征 F
        hidden_size: int,   # RNN hidden H
        vocab_size: int,
        embed_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        padding_idx: int = 0,
        batch_first: bool = True,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.num_layers = num_layers
        self.batch_first = batch_first
        self.padding_idx = padding_idx

        # 图像 encoder: 简单线性，把 F 维特征投到 H 维
        self.img_proj = nn.Linear(feature_dim, hidden_size)

        # 词嵌入
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=padding_idx)

        # RNN 解码器
        self.rnn = RNNBlock(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=batch_first,
            dropout=dropout,
        )

        # 注意力
        self.attn = DotAttention()

        # 将 [h_t; context_t] 融合
        self.W_c = nn.Linear(2 * hidden_size, hidden_size)
        # 输出到 vocab
        self.fc_out = nn.Linear(hidden_size, vocab_size)

    def encode_images(self, img_feats):
        """
        img_feats: (B,S,F)  —— 已有的图像区域特征（例如 CNN 的 feature map 展平）
        return:
          enc_outputs: (B,S,H)
          enc_init_hidden: (num_layers,B,H) 初始化 decoder hidden
        """
        enc_outputs = torch.tanh(self.img_proj(img_feats))  # (B,S,H)

        # 用所有区域的平均作为初始 hidden
        h0 = enc_outputs.mean(dim=1)                        # (B,H)
        # (num_layers,B,H)
        enc_init_hidden = h0.unsqueeze(0).repeat(self.num_layers, 1, 1)
        return enc_outputs, enc_init_hidden

    def forward(self, img_feats, captions_in):
        """
        img_feats:   (B,S,F)   图像特征序列
        captions_in: (B,T)     decoder 输入序列（<bos> 开头）

        return:
          logits: (B,T,vocab_size)
          attn_weights_all: (B,T,S)
        """
        B = img_feats.size(0)

        # 1) 编码图像
        enc_outputs, enc_hidden = self.encode_images(img_feats)  # (B,S,H), (L,B,H)
        src_mask = None  # 如果某些位置是 padding，就在这里构造 mask (B,S)

        # 2) 解码器 RNN
        # captions_in → embedding
        emb = self.embedding(captions_in)  # (B,T,E)
        rnn_outputs, dec_hidden = self.rnn(emb, enc_hidden)  # (B,T,H)

        B, T, H = rnn_outputs.shape
        _, S, _ = enc_outputs.shape

        logits_list = []
        attn_list = []

        # 3) 每一步做注意力 + 输出
        for t in range(T):
            h_t = rnn_outputs[:, t, :]                   # (B,H)
            context_t, attn_t = self.attn(h_t, enc_outputs, src_mask)  # (B,H),(B,S)
            attn_list.append(attn_t)

            concat = torch.cat([h_t, context_t], dim=-1)  # (B,2H)
            fused = torch.tanh(self.W_c(concat))          # (B,H)
            logits_t = self.fc_out(fused)                 # (B,V)
            logits_list.append(logits_t)

        logits = torch.stack(logits_list, dim=1)          # (B,T,V)
        attn_weights_all = torch.stack(attn_list, dim=1)  # (B,T,S)
        return logits, attn_weights_all

    @torch.no_grad()
    def generate(
        self,
        img_feats,
        bos_id: int,
        max_len: int = 20,
        temperature: float = 1.0,
        sample: bool = False,
    ):
        """
        贪心 / 采样生成 caption：

        img_feats: (B,S,F)
        bos_id:    <bos> token id
        return:
          generated: (B,max_len)  不含 bos
        """
        self.eval()
        device = img_feats.device
        B = img_feats.size(0)

        enc_outputs, enc_hidden = self.encode_images(img_feats)
        src_mask = None

        # 当前输入 token
        cur_tokens = torch.full((B,), bos_id, dtype=torch.long, device=device)
        hidden = enc_hidden
        generated = []

        for _ in range(max_len):
            # 1) 嵌入 + RNN 走一步
            x = self.embedding(cur_tokens)  # (B,E)
            x = x.unsqueeze(1)              # (B,1,E)

            rnn_outputs, hidden = self.rnn(x, hidden)  # (B,1,H)
            h_t = rnn_outputs[:, -1, :]                 # (B,H)

            # 2) 注意力
            context_t, attn_t = self.attn(h_t, enc_outputs, src_mask)
            concat = torch.cat([h_t, context_t], dim=-1)
            fused = torch.tanh(self.W_c(concat))
            logits_t = self.fc_out(fused)              # (B,V)

            logits_t = logits_t / max(temperature, 1e-8)
            probs = torch.softmax(logits_t, dim=-1)

            if sample:
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                next_tokens = probs.argmax(dim=-1)

            generated.append(next_tokens)
            cur_tokens = next_tokens

        generated = torch.stack(generated, dim=1)  # (B,max_len)
        return generated


class SimpleCNNEncoder(nn.Module):
    """
    一个简单的 CNN 编码器：
      输入: images (B, C, H, W)
      输出: feature_map (B, C_out, H', W')
           以及 flatten 成序列的特征 (B, S, C_out), S = H'*W'
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 256):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, out_channels, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)  # H,W 减半

        self._init_weights()

    def _init_weights(self):
        for m in [self.conv1, self.conv2, self.conv3]:
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        x: (B,C,H,W)
        return:
          feat_map: (B,C_out,H',W')
          feat_seq:(B,S,C_out)  S = H'*W'
        """
        x = torch.relu(self.conv1(x))   # (B,64,H,W)
        x = self.pool(x)                # (B,64,H/2,W/2)

        x = torch.relu(self.conv2(x))   # (B,128,H/2,W/2)
        x = self.pool(x)                # (B,128,H/4,W/4)

        x = torch.relu(self.conv3(x))   # (B,C_out,H/4,W/4)

        B, C, H, W = x.shape
        feat_map = x
        feat_seq = x.flatten(2).transpose(1, 2)  # (B, H*W, C)

        return feat_map, feat_seq


class ImageCaptioningCNNRNNWithAttention(nn.Module):
    """
    完整图像字幕模型：
      images (B,C,H,W)
        └─> CNNEncoder:    (B,S,F)
             └─> 线性投影到 H 维: enc_outputs (B,S,H)
                  └─> RNN 解码 + Luong Attention
    """

    def __init__(
        self,
        in_channels: int,
        cnn_out_channels: int,
        hidden_size: int,
        vocab_size: int,
        embed_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        padding_idx: int = 0,
        batch_first: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.num_layers = num_layers
        self.batch_first = batch_first
        self.padding_idx = padding_idx

        # CNN encoder
        self.cnn = SimpleCNNEncoder(
            in_channels=in_channels,
            out_channels=cnn_out_channels,
        )

        # 把 CNN 输出通道映射到 RNN hidden 维度 H
        self.img_proj = nn.Linear(cnn_out_channels, hidden_size)

        # 词嵌入
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=padding_idx)

        # RNN 解码器
        self.rnn = RNNBlock(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=batch_first,
            dropout=dropout,
        )

        # 注意力
        self.attn = DotAttention()

        # [h_t; context_t] -> H
        self.W_c = nn.Linear(2 * hidden_size, hidden_size)
        # H -> vocab
        self.fc_out = nn.Linear(hidden_size, vocab_size)

    def encode_images(self, images):
        """
        images: (B,C,H,W)
        return:
          enc_outputs:    (B,S,H)  S=H'*W'
          enc_init_hidden:(num_layers,B,H)
        """
        feat_map, feat_seq = self.cnn(images)     # (B,C',H',W'), (B,S,C')
        # 投影到 hidden_size
        enc_outputs = torch.tanh(self.img_proj(feat_seq))  # (B,S,H)

        # 用图像所有 region 的平均作为初始 hidden
        h0 = enc_outputs.mean(dim=1)                     # (B,H)
        enc_init_hidden = h0.unsqueeze(0).repeat(self.num_layers, 1, 1)  # (L,B,H)
        return enc_outputs, enc_init_hidden

    def forward(self, images, captions_in):
        """
        images:     (B,C,H,W)
        captions_in:(B,T)   decoder 输入序列（<bos> 开头）
        return:
          logits: (B,T,V)
          attn_weights_all: (B,T,S)
        """
        B = images.size(0)

        # 1) CNN 编码图像
        enc_outputs, enc_hidden = self.encode_images(images)  # (B,S,H), (L,B,H)
        src_mask = None  # 如果你有 padding，可以在这里给 (B,S) 的 mask

        # 2) 文字输入嵌入 + RNN
        emb = self.embedding(captions_in)      # (B,T,E)
        rnn_outputs, dec_hidden = self.rnn(emb, enc_hidden)  # (B,T,H)

        B, T, H = rnn_outputs.shape
        _, S, _ = enc_outputs.shape

        logits_list = []
        attn_list = []

        for t in range(T):
            h_t = rnn_outputs[:, t, :]                    # (B,H)
            context_t, attn_t = self.attn(h_t, enc_outputs, src_mask)  # (B,H),(B,S)

            concat = torch.cat([h_t, context_t], dim=-1)  # (B,2H)
            fused = torch.tanh(self.W_c(concat))          # (B,H)
            logits_t = self.fc_out(fused)                 # (B,V)

            logits_list.append(logits_t)
            attn_list.append(attn_t)

        logits = torch.stack(logits_list, dim=1)           # (B,T,V)
        attn_weights_all = torch.stack(attn_list, dim=1)   # (B,T,S)
        return logits, attn_weights_all

    @torch.no_grad()
    def generate(
        self,
        images,
        bos_id: int,
        max_len: int = 20,
        temperature: float = 1.0,
        sample: bool = False,
    ):
        """
        根据图像生成 caption：
        images: (B,C,H,W)
        return:
          generated: (B,max_len)  不含 bos
        """
        self.eval()
        device = images.device
        B = images.size(0)

        enc_outputs, enc_hidden = self.encode_images(images)
        src_mask = None

        cur_tokens = torch.full((B,), bos_id, dtype=torch.long, device=device)
        hidden = enc_hidden
        generated = []

        for _ in range(max_len):
            x = self.embedding(cur_tokens).unsqueeze(1)    # (B,1,E)
            rnn_outputs, hidden = self.rnn(x, hidden)      # (B,1,H)
            h_t = rnn_outputs[:, -1, :]                    # (B,H)

            context_t, attn_t = self.attn(h_t, enc_outputs, src_mask)
            concat = torch.cat([h_t, context_t], dim=-1)
            fused = torch.tanh(self.W_c(concat))
            logits_t = self.fc_out(fused)                  # (B,V)

            logits_t = logits_t / max(temperature, 1e-8)
            probs = torch.softmax(logits_t, dim=-1)
            if sample:
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                next_tokens = probs.argmax(dim=-1)

            generated.append(next_tokens)
            cur_tokens = next_tokens

        generated = torch.stack(generated, dim=1)          # (B,max_len)
        return generated
    

# ============================================================
# 4. 手写 cross_entropy_logits（你已经在别处有，可以直接复用）
# ============================================================
def cross_entropy_logits(logits, targets):
    """
    logits: (B,C) 或 (B,T,C)
    targets: (B,) 或 (B,T) int64
    """
    if logits.dim() == 2:
        log_probs = logits - logits.logsumexp(dim=-1, keepdim=True)
        loss = -log_probs[torch.arange(logits.size(0)), targets].mean()
        return loss
    else:
        num_classes = logits.size(-1)
        logits_flat = logits.reshape(-1, num_classes)
        targets_flat = targets.reshape(-1)
        log_probs = logits_flat - logits_flat.logsumexp(dim=-1, keepdim=True)
        loss = -log_probs[torch.arange(logits_flat.size(0)), targets_flat].mean()
        return loss


# ============================================================
# 5. 训练 demo：toy image captioning
#    - 用随机“图像特征” + 随机 caption，演示训练流程
# ============================================================
from Optimizers.adam import Adam  # 用你自己写的 Adam 优化器
# 如果你没有这个，也可以暂时用:
# optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


def train_image_caption_rnn_attn():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # -------------------
    # toy 数据设定
    # -------------------
    B = 64              # batch size
    S = 49              # 图像区域数 (例如 7x7 的 feature map)
    F = 256             # 每个区域的 feature 维度
    T = 10              # caption 长度（不含 bos）

    vocab_size = 100    # 0..99, 0 做 <bos>/<pad>
    bos_id = 0

    hidden_size = 256
    embed_size = 128

    model = ImageCaptioningRNNWithAttention(
        feature_dim=F,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        embed_size=embed_size,
        num_layers=1,
        dropout=0.1,
        padding_idx=0,
        batch_first=True,
    ).to(device)

    optimizer = Adam(lr=1e-3)  # 你自己的 Optimizer

    num_epochs = 20
    num_batches = 50  # 每个 epoch 跑 50 个 toy batch

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0

        for _ in range(num_batches):
            # -------------------
            # 构造一批 toy 数据
            # -------------------
            img_feats = torch.randn(B, S, F, device=device)

            # 随机 target caption（1..vocab_size-1）
            tgt_tokens = torch.randint(
                low=1, high=vocab_size, size=(B, T), device=device
            )

            # decoder 输入：<bos> + y[:-1]
            captions_in = torch.zeros(B, T, dtype=torch.long, device=device)
            captions_in[:, 0] = bos_id
            captions_in[:, 1:] = tgt_tokens[:, :-1]

            # -------------------
            # 前向 + loss
            # -------------------
            logits, attn = model(img_feats, captions_in)  # (B,T,V)
            loss = cross_entropy_logits(logits, tgt_tokens)

            # -------------------
            # 反向 + 更新
            # -------------------
            model.zero_grad()
            loss.backward()
            optimizer.step(model.parameters())

            total_loss += loss.item()

        avg_loss = total_loss / num_batches
        print(f"[ImageCaption RNN+Attn] Epoch {epoch:02d} | loss={avg_loss:.4f}")

        # 简单测一下生成效果（当然 toy 数据下没啥意义，只是看代码通不通）
        with torch.no_grad():
            img_feats_test = torch.randn(2, S, F, device=device)
            gen_tokens = model.generate(
                img_feats_test,
                bos_id=bos_id,
                max_len=10,
                temperature=1.0,
                sample=False,
            )
            print("  Sample generated ids:", gen_tokens[0].tolist())


from Optimizers.adam import Adam  # 你自己写的 Adam
# from Losses.classification.cross_entropy_logits import cross_entropy_logits
# 如果你没单独文件，就用你现在那个 cross_entropy_logits 函数


def cross_entropy_logits(logits, targets):
    """
    logits: (B,C) or (B,T,C)
    targets: (B,) or (B,T)
    """
    if logits.dim() == 2:
        log_probs = logits - logits.logsumexp(dim=-1, keepdim=True)
        loss = -log_probs[torch.arange(logits.size(0)), targets].mean()
        return loss
    else:
        num_classes = logits.size(-1)
        logits_flat = logits.reshape(-1, num_classes)
        targets_flat = targets.reshape(-1)
        log_probs = logits_flat - logits_flat.logsumexp(dim=-1, keepdim=True)
        loss = -log_probs[torch.arange(logits_flat.size(0)), targets_flat].mean()
        return loss


def train_image_caption_cnn_rnn_attn():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # toy 设置
    B = 32          # batch size
    C = 3           # 图像通道
    H = 64          # 图像高
    W = 64          # 图像宽

    T = 12          # caption 长度（不含 bos）
    vocab_size = 100
    bos_id = 0

    hidden_size = 256
    embed_size = 128
    cnn_out_channels = 256

    model = ImageCaptioningCNNRNNWithAttention(
        in_channels=C,
        cnn_out_channels=cnn_out_channels,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        embed_size=embed_size,
        num_layers=1,
        dropout=0.1,
        padding_idx=0,
        batch_first=True,
    ).to(device)

    optimizer = Adam(lr=1e-3)

    num_epochs = 10
    num_batches = 50

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0

        for _ in range(num_batches):
            # 随机图像 & 随机 caption（只是演示）
            images = torch.randn(B, C, H, W, device=device)

            tgt_tokens = torch.randint(
                low=1, high=vocab_size,
                size=(B, T),
                device=device,
                dtype=torch.long,
            )

            # decoder 输入：bos + y[:-1]
            captions_in = torch.zeros(B, T, dtype=torch.long, device=device)
            captions_in[:, 0] = bos_id
            captions_in[:, 1:] = tgt_tokens[:, :-1]

            logits, attn = model(images, captions_in)  # (B,T,V)
            loss = cross_entropy_logits(logits, tgt_tokens)

            model.zero_grad()
            loss.backward()
            optimizer.step(model.parameters())

            total_loss += loss.item()

        avg_loss = total_loss / num_batches
        print(f"[ImageCaption CNN+RNN+Attn] Epoch {epoch:02d} | loss={avg_loss:.4f}")

        # 简单看看生成的 id（toy 数据没意义，只是验证前后流程 ok）
        with torch.no_grad():
            test_images = torch.randn(2, C, H, W, device=device)
            gen_ids = model.generate(
                test_images,
                bos_id=bos_id,
                max_len=10,
                temperature=1.0,
                sample=False,
            )
            print("  sample generated token ids:", gen_ids[0].tolist())


if __name__ == "__main__":
    train_image_caption_rnn_attn()
    train_image_caption_cnn_rnn_attn()
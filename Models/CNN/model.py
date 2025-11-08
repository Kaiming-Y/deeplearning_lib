import torch
from torch import nn


# ============================================================
# 1. 手搓 2D 卷积：Conv2d
# ============================================================
class Conv2d(nn.Module):
    """
    手写 2D 卷积 (不使用 nn.Conv2d)：
      输入:  x  (B, C_in, H, W)
      权重:  W  (C_out, C_in, Kh, Kw)
      偏置:  b  (C_out,)
      输出:  y  (B, C_out, H_out, W_out)

    H_out = (H + 2*pad_h - Kh) // stride_h + 1
    W_out = (W + 2*pad_w - Kw) // stride_w + 1
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        bias: bool = True,
    ):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride)
        if isinstance(padding, int):
            padding = (padding, padding)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size  # (Kh, Kw)
        self.stride = stride            # (Sh, Sw)
        self.padding = padding          # (Ph, Pw)

        Kh, Kw = kernel_size

        # 手搓参数
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, Kh, Kw)
        )
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None

        self.reset_parameters()

    def reset_parameters(self):
        # Kaiming 初始化（常见 CNN 初始化）
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            fan_in = self.in_channels * self.kernel_size[0] * self.kernel_size[1]
            bound = 1.0 / fan_in**0.5
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C_in, H, W)
        return: (B, C_out, H_out, W_out)
        """
        B, C_in, H, W = x.shape
        Kh, Kw = self.kernel_size
        Sh, Sw = self.stride
        Ph, Pw = self.padding

        # 手动 padding
        if Ph > 0 or Pw > 0:
            H_pad = H + 2 * Ph
            W_pad = W + 2 * Pw
            x_padded = x.new_zeros((B, C_in, H_pad, W_pad))
            x_padded[:, :, Ph:Ph + H, Pw:Pw + W] = x
        else:
            x_padded = x
            H_pad, W_pad = H, W

        # 输出尺寸
        H_out = (H_pad - Kh) // Sh + 1
        W_out = (W_pad - Kw) // Sw + 1

        # 输出张量
        out = x.new_zeros((B, self.out_channels, H_out, W_out))

        # 卷积运算：for 循环 + 展平 + 矩阵乘
        # weight_flat: (C_out, C_in * Kh * Kw)
        weight_flat = self.weight.view(self.out_channels, -1)

        for i in range(H_out):
            h_start = i * Sh
            h_end = h_start + Kh
            for j in range(W_out):
                w_start = j * Sw
                w_end = w_start + Kw

                # 取出 patch: (B, C_in, Kh, Kw)
                patch = x_padded[:, :, h_start:h_end, w_start:w_end]
                # 展平: (B, C_in * Kh * Kw)
                patch_flat = patch.reshape(B, -1)
                # 卷积：patch_flat @ W^T → (B, C_out)
                out_ij = patch_flat @ weight_flat.t()
                if self.bias is not None:
                    out_ij = out_ij + self.bias
                out[:, :, i, j] = out_ij

        return out


# ============================================================
# 2. 手搓 MaxPool2d / GlobalAvgPool2d
# ============================================================
class MaxPool2d(nn.Module):
    """
    手写 2D max pooling （不带 padding）:
      输入: (B, C, H, W)
      输出: (B, C, H_out, W_out)
    """

    def __init__(self, kernel_size: int | tuple[int, int], stride: int | tuple[int, int] | None = None):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        self.kernel_size = kernel_size

        if stride is None:
            stride = kernel_size
        if isinstance(stride, int):
            stride = (stride, stride)
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        Kh, Kw = self.kernel_size
        Sh, Sw = self.stride

        H_out = (H - Kh) // Sh + 1
        W_out = (W - Kw) // Sw + 1

        out = x.new_zeros((B, C, H_out, W_out))

        for i in range(H_out):
            h_start = i * Sh
            h_end = h_start + Kh
            for j in range(W_out):
                w_start = j * Sw
                w_end = w_start + Kw

                # patch: (B, C, Kh, Kw)
                patch = x[:, :, h_start:h_end, w_start:w_end]
                # (B, C, Kh*Kw) → dim=-1 max
                out[:, :, i, j] = patch.view(B, C, -1).max(dim=-1).values

        return out


class MyGlobalAvgPool2d(nn.Module):
    """
    Global Average Pool:
      (B, C, H, W) → (B, C)
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(2, 3))


# ============================================================
# 3. 基本卷积块：ConvBlock (Conv + BN? + ReLU)
#    为了简化考试，这里只用 Conv + ReLU
# ============================================================
class ConvBlock(nn.Module):
    """
    基础卷积块:
      Conv2d (handmade) → ReLU
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 1,
    ):
        super().__init__()
        self.conv = Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = torch.relu(x)
        return x


# ============================================================
# 4. ResNet 残差块：ResBlock
#    关键: 主分支两次 ConvBlock，旁路 skip 连接（可 downsample）
# ============================================================
class ResBlock(nn.Module):
    """
    简化版 ResNet Basic Block (不使用 nn.Conv2d)：

    结构：
      input: x (B, C_in, H, W)

      主分支:
        out = ConvBlock(C_in → C_out, stride=stride)
        out = ConvBlock(C_out → C_out, stride=1)

      旁路:
        if C_in != C_out or stride != 1:
            shortcut = Conv2d(C_in → C_out, kernel_size=1, stride=stride)
        else:
            shortcut = identity

      输出:
        y = ReLU(out + shortcut)

    适用于:
      - C_in == C_out, stride=1: 普通残差块
      - C_in != C_out 或 stride>1: 下采样残差块
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int | tuple[int, int] = 1,
    ):
        super().__init__()
        # 确保 stride 是 tuple，方便传给 conv
        if isinstance(stride, int):
            stride_tuple = (stride, stride)
        else:
            stride_tuple = stride

        # 主分支
        self.conv1 = ConvBlock(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride_tuple,
            padding=1,
        )
        # 第二个 conv stride=1，保持尺寸
        self.conv2 = Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
        )

        # 旁路: 通道或空间尺寸不匹配时，用 1x1 conv 调整
        if in_channels != out_channels or stride_tuple != (1, 1):
            self.downsample = Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride_tuple,
                padding=0,
                bias=True,
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x

        out = self.conv1(x)        # Conv + ReLU
        out = self.conv2(out)      # Conv (no ReLU yet)

        if self.downsample is not None:
            shortcut = self.downsample(x)

        out = out + shortcut
        out = torch.relu(out)
        return out


# ============================================================
# 5. 简单 CNN 分类器：SimpleCNNClassifier
#    适合 MNIST / 小图，结构接近 LeNet
# ============================================================
class SimpleCNNClassifier(nn.Module):
    """
    手搓卷积 + 手搓池化的简单 CNN 分类器.

    默认配置适合 MNIST:
      输入: (B, 1, 28, 28)
      conv1: 1 → 16, 3x3, padding=1 → (B,16,28,28)
      pool1: 2x2 → (B,16,14,14)
      conv2: 16 → 32 → (B,32,14,14)
      pool2: 2x2 → (B,32,7,7)
      flatten: 32*7*7 → 128 → num_classes
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 10):
        super().__init__()
        self.conv1 = ConvBlock(
            in_channels,
            16,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.pool1 = MaxPool2d(kernel_size=2, stride=2)  # (H,W) / 2

        self.conv2 = ConvBlock(
            16,
            32,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.pool2 = MaxPool2d(kernel_size=2, stride=2)  # 再 / 2

        # 这里假设输入 28x28 → 7x7
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        x = self.conv1(x)   # (B,16,28,28)
        x = self.pool1(x)   # (B,16,14,14)

        x = self.conv2(x)   # (B,32,14,14)
        x = self.pool2(x)   # (B,32,7,7)

        B, C, H, W = x.shape
        x = x.view(B, -1)   # (B,32*7*7)
        x = torch.relu(self.fc1(x))
        logits = self.fc2(x)
        return logits


# ============================================================
# 6. ResNet 风格小网络：ResNetSmall
#    用 ResBlock 堆叠，适合 CIFAR10/小图
# ============================================================
class ResNetSmall(nn.Module):
    """
    简化 ResNet:
      stem: ConvBlock(in_channels → 16)
      layer1: 2 个 ResBlock(16 → 16)
      layer2: 2 个 ResBlock(16 → 32, stride=2)  // 下采样
      layer3: 2 个 ResBlock(32 → 64, stride=2)  // 下采样
      global avg pool → FC

    假设输入是 CIFAR10 (B,3,32,32):
      32x32 → layer2 后 16x16 → layer3 后 8x8 → GAP → (B,64)
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 10):
        super().__init__()
        self.stem = ConvBlock(
            in_channels,
            16,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        # stage 1: 16 channels, 不下采样
        self.layer1 = nn.Sequential(
            ResBlock(16, 16, stride=1),
            ResBlock(16, 16, stride=1),
        )

        # stage 2: 16 → 32, 下采样 stride=2
        self.layer2 = nn.Sequential(
            ResBlock(16, 32, stride=2),
            ResBlock(32, 32, stride=1),
        )

        # stage 3: 32 → 64, 下采样 stride=2
        self.layer3 = nn.Sequential(
            ResBlock(32, 64, stride=2),
            ResBlock(64, 64, stride=1),
        )

        self.gap = MyGlobalAvgPool2d()  # (B,64,H,W) → (B,64)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.gap(x)          # (B,64)
        logits = self.fc(x)      # (B,num_classes)
        return logits


# ============================================================
# 7. CNN 特征提取器 + 上层 MLP 分类器
# ============================================================
class CNNFeatureExtractor(nn.Module):
    """
    CNN encoder: 输出一个定长向量 (B, feat_dim)，可接 RNN/MLP/Transformer 等。
    """

    def __init__(self, in_channels: int = 3, feat_dim: int = 256):
        super().__init__()
        self.conv1 = ConvBlock(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.pool1 = MaxPool2d(2, 2)   # /2

        self.conv2 = ConvBlock(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool2 = MaxPool2d(2, 2)   # /2

        self.conv3 = ConvBlock(64, 128, kernel_size=3, stride=1, padding=1)
        self.pool3 = MaxPool2d(2, 2)   # /2

        self.gap = MyGlobalAvgPool2d()
        self.fc = nn.Linear(128, feat_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.pool3(x)

        x = self.gap(x)      # (B,128)
        feat = self.fc(x)    # (B,feat_dim)
        return feat


class CNNPlusMLPClassifier(nn.Module):
    """
    CNN encoder + MLP 头的分类器.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 10, feat_dim: int = 256):
        super().__init__()
        self.encoder = CNNFeatureExtractor(in_channels=in_channels, feat_dim=feat_dim)
        self.mlp_head = nn.Sequential(
            nn.ReLU(),
            nn.Linear(feat_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)  # (B,feat_dim)
        logits = self.mlp_head(feat)
        return logits
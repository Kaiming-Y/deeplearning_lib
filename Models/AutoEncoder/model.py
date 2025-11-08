import torch
from torch import nn
import torch.nn.functional as F


class MLPAutoencoder(nn.Module):
    """
    最基础的 MLP Autoencoder:
      x ∈ R^D
      encoder:  D → ... → code_dim
      decoder:  code_dim → ... → D

    用法:
      ae = MLPAutoencoder(input_dim=784, hidden_dims=[256,128], code_dim=32)
      x_hat, code = ae(x)
    """

    def __init__(self, input_dim: int, hidden_dims=(256, 128), code_dim=32,
                 activation="relu"):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = list(hidden_dims)
        self.code_dim = code_dim
        self.activation = activation

        # ----- encoder -----
        enc_layers = []
        prev_dim = input_dim
        for h in self.hidden_dims:
            enc_layers.append(nn.Linear(prev_dim, h))
            prev_dim = h
        # 最后一层映射到 code_dim
        enc_layers.append(nn.Linear(prev_dim, code_dim))
        self.encoder = nn.ModuleList(enc_layers)

        # ----- decoder -----
        dec_layers = []
        prev_dim = code_dim
        for h in reversed(self.hidden_dims):
            dec_layers.append(nn.Linear(prev_dim, h))
            prev_dim = h
        dec_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.ModuleList(dec_layers)

    def _act(self, x):
        if self.activation == "relu":
            return F.relu(x)
        elif self.activation == "tanh":
            return torch.tanh(x)
        elif self.activation == "sigmoid":
            return torch.sigmoid(x)
        else:
            return x  # 线性

    def encode(self, x):
        """
        x: (B, D)
        return: code: (B, code_dim)
        """
        h = x
        for i, layer in enumerate(self.encoder):
            h = layer(h)
            # 最后一层通常也加非线性 (可以按需要调整)
            if i != len(self.encoder) - 1:
                h = self._act(h)
        code = h
        return code

    def decode(self, code):
        """
        code: (B, code_dim)
        return: x_hat: (B, D)
        """
        h = code
        for i, layer in enumerate(self.decoder):
            h = layer(h)
            if i != len(self.decoder) - 1:
                h = self._act(h)
            # 最后一层输出可以视情况加 sigmoid（如果输入是 0~1 的图像）
        x_hat = h
        return x_hat

    def forward(self, x):
        code = self.encode(x)
        x_hat = self.decode(code)
        return x_hat, code
    
    
class StackedAutoencoder(nn.Module):
    """
    Stacked Autoencoder (SAE)

    结构：
      输入维度: layer_dims[0]
      隐层: layer_dims[1:-1]
      代码层: layer_dims[-1]

    encoder: Linear + 激活 堆叠
    decoder: 镜像的 Linear + 激活 堆叠，最后一层输出重构 x_hat

    例子:
      layer_dims = [784, 512, 256, 64]
      ->  enc: 784->512->256->64
          dec: 64->256->512->784
    """

    def __init__(self, layer_dims, activation="relu"):
        super().__init__()
        assert len(layer_dims) >= 2
        self.layer_dims = layer_dims
        self.activation = activation

        # ---------- encoder ----------
        enc_layers = []
        for in_dim, out_dim in zip(layer_dims[:-1], layer_dims[1:]):
            enc_layers.append(nn.Linear(in_dim, out_dim))
        self.encoder = nn.ModuleList(enc_layers)

        # ---------- decoder ----------
        dec_layers = []
        rev_dims = list(reversed(layer_dims))
        for in_dim, out_dim in zip(rev_dims[:-1], rev_dims[1:]):
            dec_layers.append(nn.Linear(in_dim, out_dim))
        self.decoder = nn.ModuleList(dec_layers)

    def _act(self, x):
        if self.activation == "relu":
            return F.relu(x)
        elif self.activation == "tanh":
            return torch.tanh(x)
        elif self.activation == "sigmoid":
            return torch.sigmoid(x)
        else:
            return x

    def encode(self, x):
        """
        从输入一路 encode 到最顶层 code。
        x: (B, D0) -> code: (B, Dk)
        """
        h = x
        for i, layer in enumerate(self.encoder):
            h = layer(h)
            # 顶层是否加激活，看你喜好，一般可以加也可以不加
            if i != len(self.encoder) - 1:
                h = self._act(h)
        return h  # code

    def decode(self, code):
        """
        从顶层 code decode 回输入空间。
        code: (B, Dk) -> x_hat: (B, D0)
        """
        h = code
        for i, layer in enumerate(self.decoder):
            h = layer(h)
            if i != len(self.decoder) - 1:
                h = self._act(h)
        return h

    def forward(self, x):
        code = self.encode(x)
        x_hat = self.decode(code)
        return x_hat, code
    

class LinearMDAE(nn.Module):
    """
    线性 mDAE (Marginalized Denoising Autoencoder) 简化实现：

    - 输入维度: D
    - Masking noise: 每个特征以概率 p 被“抹掉”，保留概率 q = 1-p
    - 假设线性重构：x_hat = x @ W
    - 通过闭式解一次性算 W，而不是用 SGD 训练。

    关键步骤：
      1. 用数据估计协方差矩阵 S = X^T X / N
      2. 构造 Q, P (考虑 mask 噪声的期望)
      3. 解线性方程得到 W = P (Q + λI)^(-1)
    """

    def __init__(self, input_dim: int,
                 corruption_prob: float = 0.3,
                 lam: float = 1e-4,
                 device: str = "cpu"):
        super().__init__()
        self.input_dim = input_dim
        self.p = corruption_prob
        self.q = 1.0 - corruption_prob
        self.lam = lam
        self.device = device

        # W: (D, D)，不需要梯度（闭式解）
        self.W = nn.Parameter(
            torch.zeros(input_dim, input_dim, device=device),
            requires_grad=False
        )

    @torch.no_grad()
    def fit_from_loader(self, train_loader, device: str | None = None):
        """
        从 dataloader 估计协方差矩阵 S，然后一次性算出 W。

        train_loader: 返回 (x, y) 或 (x, _) 都行，这里只用 x。
          x 一般是图像: (B, C, H, W)，我们会展平成 (B, D)。
        """
        if device is not None:
            self.device = device
        self.to(self.device)

        sum_xxt = None
        n_total = 0

        # 1. 累积 X^T X
        for batch in train_loader:
            if isinstance(batch, (list, tuple)):
                x = batch[0]
            else:
                x = batch
            x = x.to(self.device)
            x = x.view(x.size(0), -1)  # 展平: (B, D)

            if sum_xxt is None:
                D = x.size(1)
                sum_xxt = torch.zeros(D, D, device=self.device)

            sum_xxt += x.t() @ x   # (D,D)
            n_total += x.size(0)

        if n_total == 0:
            raise ValueError("train_loader 里一个样本都没有...")

        # 2. S = X^T X / N
        S = sum_xxt / float(n_total)   # (D,D)

        q = self.q
        lam = self.lam
        D = self.input_dim

        # 3. 构造 Q, P (简化版 mask-noise 期望)
        # 对角线: Q_ii = q * S_ii
        # 其它:   Q_ij = q^2 * S_ij
        Q = (q ** 2) * S.clone()
        diag_S = torch.diag(S)
        Q[range(D), range(D)] = q * diag_S

        # P = q * S
        P = q * S

        # 4. 解 (Q + λI) 的线性方程：
        #    W = P (Q + λI)^(-1)
        I = torch.eye(D, device=self.device)
        A = Q + lam * I    # (D,D)

        # solve A^T X^T = P^T 也行，这里直接 inv 也可以，维度一般不太大
        A_inv = torch.linalg.inv(A)
        W = P @ A_inv      # (D,D)

        self.W.data.copy_(W)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, D) 展平后的输入
        return: x_hat: (B, D)
        """
        x = x.to(self.device)
        return x @ self.W

    @torch.no_grad()
    def encode(self, x: torch.Tensor, code_dim: int | None = None) -> torch.Tensor:
        """
        用 mDAE 的 W 做一个“线性特征提取”:
          h = x @ W^T，必要时取前 code_dim 个特征。
        """
        x = x.to(self.device)
        h = x @ self.W.t()    # (B, D)
        if code_dim is not None and code_dim < self.input_dim:
            h = h[:, :code_dim]
        return h
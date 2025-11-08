# train_sae_pretrain_finetune.py
import torch
import torch.nn.functional as F
from torch import nn

from ..model import MLPAutoencoder, StackedAutoencoder
from Utils.dataset_utils import get_mnist_cnn_loaders
from Utils.seed_utils import set_seed
from Utils.plot_utils import plot_loss_curves, plot_acc_curves


# ---------------------------------------------------------
# 工具函数：从一层 AE 得到编码后的特征
# ---------------------------------------------------------
@torch.no_grad()
def get_codes(ae, dataloader, device):
    ae.eval()
    codes, labels = [], []
    for x, y in dataloader:
        x = x.to(device).view(x.size(0), -1)
        _, h = ae(x)
        codes.append(h.cpu())
        labels.append(y)
    return torch.cat(codes, dim=0), torch.cat(labels, dim=0)


# ---------------------------------------------------------
# 两层逐层预训练
# ---------------------------------------------------------
def layerwise_pretrain(train_loader, device="cuda"):
    # --------- AE1: 784 -> 512 -> 784 ---------
    ae1 = MLPAutoencoder(784, hidden_dims=(), code_dim=512, activation="relu").to(device)
    opt1 = torch.optim.Adam(ae1.parameters(), lr=1e-3)

    for epoch in range(5):
        ae1.train()
        total_loss = 0.0
        n = 0
        for x, _ in train_loader:
            x = x.to(device).view(x.size(0), -1)
            x_hat, _ = ae1(x)
            loss = F.mse_loss(x_hat, x)
            opt1.zero_grad(); loss.backward(); opt1.step()
            total_loss += loss.item() * x.size(0); n += x.size(0)
        print(f"[AE1] Epoch {epoch+1}: loss={total_loss/n:.4f}")

    # --------- AE2: 512 -> 256 -> 512 ---------
    codes1, labels1 = get_codes(ae1, train_loader, device)
    dataset_h1 = torch.utils.data.TensorDataset(codes1, labels1)
    loader_h1 = torch.utils.data.DataLoader(dataset_h1, batch_size=128, shuffle=True)

    ae2 = MLPAutoencoder(512, hidden_dims=(), code_dim=256, activation="relu").to(device)
    opt2 = torch.optim.Adam(ae2.parameters(), lr=1e-3)

    for epoch in range(5):
        ae2.train()
        total_loss = 0.0; n = 0
        for h1, _ in loader_h1:
            h1 = h1.to(device)
            h1_hat, _ = ae2(h1)
            loss = F.mse_loss(h1_hat, h1)
            opt2.zero_grad(); loss.backward(); opt2.step()
            total_loss += loss.item() * h1.size(0); n += h1.size(0)
        print(f"[AE2] Epoch {epoch+1}: loss={total_loss/n:.4f}")

    return ae1, ae2


# ---------------------------------------------------------
# SAE + 分类头：Fine-tune 阶段
# ---------------------------------------------------------
class SAEClassifier(nn.Module):
    def __init__(self, layer_dims, num_classes=10, activation="relu"):
        super().__init__()
        self.sae = StackedAutoencoder(layer_dims, activation)
        self.classifier = nn.Linear(layer_dims[-1], num_classes)

    def forward(self, x):
        code = self.sae.encode(x)
        return self.classifier(code)


# ---------------------------------------------------------
# Fine-tuning 主循环
# ---------------------------------------------------------
def train_and_finetune():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, val_loader = get_mnist_cnn_loaders(batch_size=128)

    # 1️⃣ 无监督逐层预训练
    ae1, ae2 = layerwise_pretrain(train_loader, device=device)

    # 2️⃣ 构造 SAE 分类器（用预训练权重初始化）
    layer_dims = [784, 512, 256]
    model = SAEClassifier(layer_dims, num_classes=10, activation="relu").to(device)

    # 拷贝预训练好的权重
    with torch.no_grad():
        model.sae.encoder[0].weight.copy_(ae1.encoder[0].weight)
        model.sae.encoder[0].bias.copy_(ae1.encoder[0].bias)
        model.sae.encoder[1].weight.copy_(ae2.encoder[0].weight)
        model.sae.encoder[1].bias.copy_(ae2.encoder[0].bias)

    # 3️⃣ 微调阶段：监督学习
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    num_epochs = 10
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, num_epochs + 1):
        # ---- train ----
        model.train()
        total_loss = 0.0; total_correct = 0; n = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            x = x.view(x.size(0), -1)
            logits = model(x)
            loss = F.cross_entropy(logits, y)

            opt.zero_grad(); loss.backward(); opt.step()

            total_loss += loss.item() * x.size(0)
            total_correct += (logits.argmax(1) == y).sum().item()
            n += x.size(0)

        train_loss = total_loss / n
        train_acc = total_correct / n

        # ---- val ----
        model.eval()
        total_loss = 0.0; total_correct = 0; n = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                x = x.view(x.size(0), -1)
                logits = model(x)
                loss = F.cross_entropy(logits, y)
                total_loss += loss.item() * x.size(0)
                total_correct += (logits.argmax(1) == y).sum().item()
                n += x.size(0)
        val_loss = total_loss / n
        val_acc = total_correct / n

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"[FineTune][Epoch {epoch:02d}] "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.3f}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.3f}"
        )

    plot_loss_curves(history, save_path="sae_finetune_loss.png", show=False)
    plot_acc_curves(history, save_path="sae_finetune_acc.png", show=False)


if __name__ == "__main__":
    train_and_finetune()
# train_dae_mnist.py
import torch
import torch.nn.functional as F

from ..model import MLPAutoencoder
from Optimizers.adam import Adam
from Utils.dataset_utils import get_mnist_cnn_loaders
from Utils.seed_utils import set_seed
from Utils.plot_utils import plot_loss_curves


def add_masking_noise(x, p=0.3):
    if p <= 0:
        return x
    mask = (torch.rand_like(x) > p).float()
    return x * mask


def add_gaussian_noise(x, sigma=0.1):
    if sigma <= 0:
        return x
    noise = torch.randn_like(x) * sigma
    return x + noise


def train_one_epoch_dae(model, dataloader, optimizer, device,
                        noise_type="mask", p=0.3, sigma=0.1):
    model.train()
    total_loss = 0.0
    n_samples = 0

    for x, _ in dataloader:
        x = x.to(device)
        x = x.view(x.size(0), -1)  # (B,784)

        # ----- 加噪 -----
        if noise_type == "mask":
            x_noisy = add_masking_noise(x, p=p)
        elif noise_type == "gauss":
            x_noisy = add_gaussian_noise(x, sigma=sigma)
        else:
            x_noisy = x

        # ----- 前向：输入是 noisy，target 是原始 x -----
        x_hat, _ = model(x_noisy)
        loss = F.mse_loss(x_hat, x)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        n_samples += x.size(0)

    return total_loss / n_samples


@torch.no_grad()
def evaluate_dae(model, dataloader, device, noise_type="mask", p=0.3, sigma=0.1):
    """
    验证时可以选择：
      - 评估 "降噪能力"：输入 noisy，看重构原始 x 的误差（和训练一样）
      - 或者评估 "autoencoder 本身"：直接 x → x_hat。
    这里为了和训练对齐，用 noisy 输入。
    """
    model.eval()
    total_loss = 0.0
    n_samples = 0

    for x, _ in dataloader:
        x = x.to(device)
        x = x.view(x.size(0), -1)

        if noise_type == "mask":
            x_noisy = add_masking_noise(x, p=p)
        elif noise_type == "gauss":
            x_noisy = add_gaussian_noise(x, sigma=sigma)
        else:
            x_noisy = x

        x_hat, _ = model(x_noisy)
        loss = F.mse_loss(x_hat, x)

        total_loss += loss.item() * x.size(0)
        n_samples += x.size(0)

    return total_loss / n_samples


def main():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, val_loader = get_mnist_cnn_loaders(batch_size=128)

    model = MLPAutoencoder(
        input_dim=784,
        hidden_dims=(256, 128),
        code_dim=32,
        activation="relu",
    ).to(device)

    optimizer = Adam(lr=1e-3)

    num_epochs = 20
    history = {
        "train_loss": [],
        "val_loss": [],
    }

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch_dae(
            model, train_loader, optimizer, device,
            noise_type="mask", p=0.3, sigma=0.1
        )
        val_loss = evaluate_dae(
            model, val_loader, device,
            noise_type="mask", p=0.3, sigma=0.1
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"[DAE][Epoch {epoch:02d}] "
            f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}"
        )

    plot_loss_curves(history, save_path="dae_mnist_loss.png", show=False)


if __name__ == "__main__":
    main()
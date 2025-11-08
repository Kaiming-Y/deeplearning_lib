# train_mdae_mnist.py
import torch
import torch.nn.functional as F

from ..model import LinearMDAE
from Utils.dataset_utils import get_mnist_cnn_loaders
from Utils.seed_utils import set_seed
from Utils.plot_utils import plot_loss_curves


@torch.no_grad()
def evaluate_mdae(model, dataloader, device):
    """
    评估 mDAE 的平均重构误差（MSE）。
    """
    model.eval()
    total_loss = 0.0
    n_samples = 0

    for batch in dataloader:
        if isinstance(batch, (list, tuple)):
            x = batch[0]
        else:
            x = batch
        x = x.to(device)
        x = x.view(x.size(0), -1)   # (B, D)

        x_hat = model(x)
        loss = F.mse_loss(x_hat, x, reduction="sum")  # sum 后面再 / N

        total_loss += loss.item()
        n_samples += x.size(0)

    return total_loss / n_samples


def main():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 用原来的 MNIST loader（只是用 x，不用 y）
    train_loader, val_loader = get_mnist_cnn_loaders(batch_size=256)

    input_dim = 28 * 28  # MNIST
    model = LinearMDAE(
        input_dim=input_dim,
        corruption_prob=0.3,
        lam=1e-4,
        device=device,
    )

    # ------------ 1. 用训练集拟合闭式解 W ------------
    print("Fitting mDAE (closed-form)...")
    model.fit_from_loader(train_loader, device=device)

    # ------------ 2. 评估重构误差 ------------
    train_loss = evaluate_mdae(model, train_loader, device)
    val_loss = evaluate_mdae(model, val_loader, device)

    print(f"[mDAE] train_recon_mse={train_loss:.4f}, val_recon_mse={val_loss:.4f}")

    # 这边 history 只是为了和之前风格统一，虽然只有一个点
    history = {
        "train_loss": [train_loss],
        "val_loss": [val_loss],
    }
    plot_loss_curves(history, save_path="mdae_mnist_loss.png", show=False)


if __name__ == "__main__":
    main()
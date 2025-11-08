# train_ae_mnist.py
import torch
import torch.nn.functional as F

from ..model import MLPAutoencoder
from Optimizers.adam import Adam
from Utils.dataset_utils import get_mnist_cnn_loaders
from Utils.seed_utils import set_seed
from Utils.plot_utils import plot_loss_curves


def train_one_epoch_ae(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0.0
    n_samples = 0

    for x, _ in dataloader:   # label 不需要，用 _ 占位
        x = x.to(device)
        # MNIST: (B,1,28,28) → (B,784)
        x = x.view(x.size(0), -1)

        x_hat, _ = model(x)
        loss = F.mse_loss(x_hat, x)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        n_samples += x.size(0)

    return total_loss / n_samples


@torch.no_grad()
def evaluate_ae(model, dataloader, device):
    model.eval()
    total_loss = 0.0
    n_samples = 0

    for x, _ in dataloader:
        x = x.to(device)
        x = x.view(x.size(0), -1)

        x_hat, _ = model(x)
        loss = F.mse_loss(x_hat, x)

        total_loss += loss.item() * x.size(0)
        n_samples += x.size(0)

    return total_loss / n_samples


def main():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, val_loader = get_mnist_cnn_loaders(batch_size=128)

    # 28*28=784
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
        train_loss = train_one_epoch_ae(model, train_loader, optimizer, device)
        val_loss = evaluate_ae(model, val_loader, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"[AE][Epoch {epoch:02d}] "
            f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}"
        )

    plot_loss_curves(history, save_path="ae_mnist_loss.png", show=False)


if __name__ == "__main__":
    main()
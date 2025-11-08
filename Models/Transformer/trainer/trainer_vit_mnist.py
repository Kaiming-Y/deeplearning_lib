# train_vit_mnist.py
import torch

from ..vit import VisionTransformer
from ..model import cross_entropy_logits
from Optimizers.adam import Adam
from Utils.dataset_utils import get_mnist_cnn_loaders
from Utils.train_utils import train_one_epoch_classification, evaluate_classification
from Utils.seed_utils import set_seed
from Utils.plot_utils import plot_loss_curves, plot_acc_curves


def main():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # MNIST: (B,1,28,28)
    train_loader, val_loader = get_mnist_cnn_loaders(batch_size=64)

    # 配一个适合 MNIST 的 ViT
    model = VisionTransformer(
        img_size=28,        # MNIST 的 H=W=28
        patch_size=7,       # 28 / 7 = 4 -> 4x4=16 patch
        in_channels=1,      # MNIST 是单通道
        num_classes=10,
        d_model=256,        # 可以小一点，方便训练
        depth=4,            # encoder block 数量
        num_heads=4,
        d_ff=512,
        dropout=0.1,
    ).to(device)

    optimizer = Adam(lr=1e-3)
    loss_fn = cross_entropy_logits

    num_epochs = 10
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_one_epoch_classification(
            model, train_loader, loss_fn, optimizer, device
        )
        val_loss, val_acc = evaluate_classification(
            model, val_loader, loss_fn, device
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"[Epoch {epoch:02d}] "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.3f}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.3f}"
        )

    # 画 loss / acc 曲线
    plot_loss_curves(history, save_path="vit_mnist_loss.png", show=False)
    plot_acc_curves(history, save_path="vit_mnist_acc.png", show=False)


if __name__ == "__main__":
    main()
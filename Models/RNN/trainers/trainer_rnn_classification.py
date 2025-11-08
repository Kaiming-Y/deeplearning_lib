import torch

from ..model import RNNClassifier, cross_entropy_logits
from Optimizers.adam import Adam   # 你自己写的 Adam
from Utils.dataset_utils import get_classification_loaders
from Utils.train_utils import (
    train_one_epoch_classification,
    evaluate_classification,
)
from Utils.seed_utils import set_seed
from Utils.plot_utils import plot_loss_curves, plot_acc_curves


def main():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 数据
    train_loader, val_loader = get_classification_loaders(
        batch_size=64, seq_len=15, input_dim=8
    )

    # 模型
    model = RNNClassifier(
        input_size=8,
        hidden_size=64,
        num_classes=2,
        num_layers=2,
        bidirectional=True,
        batch_first=True,
        dropout=0.3,
    ).to(device)

    # 优化器 & loss（用你自己的）
    optimizer = Adam(lr=1e-3)
    loss_fn = cross_entropy_logits

    num_epochs = 20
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

    # 画图（可选）
    plot_loss_curves(history, save_path="rnn_cls_loss.png", show=False)
    plot_acc_curves(history, save_path="rnn_cls_acc.png", show=False)


if __name__ == "__main__":
    main()
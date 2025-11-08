# train_transformer_classifier.py
import torch

from ..model import TransformerClassifier, cross_entropy_logits
from Optimizers.adam import Adam
from Utils.dataset_utils import get_text_classification_loaders  # 或 get_classification_loaders
from Utils.train_utils import (
    train_one_epoch_classification,
    evaluate_classification,
)
from Utils.seed_utils import set_seed
from Utils.plot_utils import plot_loss_curves, plot_acc_curves


def main():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ------------------------------------------------------------------
    # 假定这个函数返回:
    #   train_loader, val_loader
    #   每个 batch: (input_ids, labels)
    #   input_ids: (B, L)  int64
    #   labels:    (B,)    int64
    # 你可以用自己的数据加载函数，只要保证这两个就行
    # ------------------------------------------------------------------
    vocab_size = 20000
    max_len = 128
    num_classes = 5

    train_loader, val_loader = get_text_classification_loaders(
        batch_size=64,
        max_len=max_len,
        vocab_size=vocab_size,
        num_classes=num_classes,
    )

    model = TransformerClassifier(
        vocab_size=vocab_size,
        num_classes=num_classes,
        d_model=256,
        num_layers=4,
        num_heads=4,
        d_ff=1024,
        max_len=max_len,
        dropout=0.1,
        padding_idx=0,
    ).to(device)

    optimizer = Adam(lr=1e-3)
    loss_fn = cross_entropy_logits  # 支持 (B,C)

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

    plot_loss_curves(history, save_path="transformer_cls_loss.png", show=False)
    plot_acc_curves(history, save_path="transformer_cls_acc.png", show=False)


if __name__ == "__main__":
    main()
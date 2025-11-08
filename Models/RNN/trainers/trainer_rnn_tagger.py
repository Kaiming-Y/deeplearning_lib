import torch

from ..model import RNNSequenceTagger, cross_entropy_logits
from Optimizers.adam import Adam
from Utils.dataset_utils import get_tagger_loaders
from Utils.train_utils import (
    train_one_epoch_tagger,
    evaluate_tagger,
)
from Utils.seed_utils import set_seed
from Utils.plot_utils import plot_loss_curves, plot_acc_curves


def main():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, val_loader = get_tagger_loaders(
        batch_size=64, seq_len=12, input_dim=6
    )

    model = RNNSequenceTagger(
        input_size=6,
        hidden_size=64,
        num_classes=2,     # toy example: tag 0/1
        num_layers=1,
        bidirectional=True,
        batch_first=True,
        dropout=0.2,
    ).to(device)

    optimizer = Adam(lr=1e-3)
    loss_fn = cross_entropy_logits  # 支持 (B,T,C) vs (B,T)

    num_epochs = 15
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_one_epoch_tagger(
            model, train_loader, loss_fn, optimizer, device
        )
        val_loss, val_acc = evaluate_tagger(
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

    plot_loss_curves(history, save_path="rnn_tagger_loss.png", show=False)
    plot_acc_curves(history, save_path="rnn_tagger_acc.png", show=False)


if __name__ == "__main__":
    main()
import torch

from ..model import LSTMLanguageModel, cross_entropy_logits
from Optimizers.adam import Adam
from Utils.dataset_utils import get_lm_loaders
from Utils.train_utils import (
    train_one_epoch_lm,
    evaluate_lm,
)
from Utils.seed_utils import set_seed
from Utils.metrics import perplexity
from Utils.plot_utils import plot_loss_curves


def main():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vocab_size = 200
    seq_len = 20
    batch_size = 64

    train_loader, val_loader = get_lm_loaders(
        batch_size=batch_size, seq_len=seq_len, vocab_size=vocab_size
    )

    model = LSTMLanguageModel(
        vocab_size=vocab_size,
        embed_size=64,
        hidden_size=128,
        num_layers=2,
        dropout=0.3,
        batch_first=True,
    ).to(device)

    optimizer = Adam(lr=1e-3)
    loss_fn = cross_entropy_logits  # 支持 (B,T,V) vs (B,T)

    num_epochs = 20
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_ppl": [],
        "val_ppl": [],
    }

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch_lm(
            model, train_loader, loss_fn, optimizer, device
        )
        val_loss = evaluate_lm(
            model, val_loader, loss_fn, device
        )

        train_ppl = perplexity(torch.tensor(train_loss))
        val_ppl = perplexity(torch.tensor(val_loss))

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_ppl"].append(train_ppl)
        history["val_ppl"].append(val_ppl)

        print(
            f"[Epoch {epoch:02d}] "
            f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
            f"train_ppl={train_ppl:.2f}, val_ppl={val_ppl:.2f}"
        )

    plot_loss_curves(history, save_path="lstm_lm_loss.png", show=False)


if __name__ == "__main__":
    main()
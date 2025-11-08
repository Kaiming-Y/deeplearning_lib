import numpy as np
import matplotlib.pyplot as plt


def plot_loss_curves(history, show=True, ax=None):
    """
    画 train_loss / val_loss 曲线。

    history: dict，至少包含:
        history["train_loss"] = list of float
        可选 history["val_loss"]

    show : 是否在函数内 plt.show()
    ax   : 可选，传入已有的 matplotlib Axes
    """
    train_loss = history.get("train_loss", None)
    val_loss = history.get("val_loss", None)

    if train_loss is None:
        raise ValueError("history 必须至少包含 'train_loss'")

    epochs = np.arange(1, len(train_loss) + 1)

    if ax is None:
        fig, ax = plt.subplots()

    ax.plot(epochs, train_loss, label="train_loss")
    if val_loss is not None:
        ax.plot(epochs, val_loss, label="val_loss")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss curves")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.3)

    if show and ax is not None:
        plt.show()

    return ax


def plot_loss_and_accuracy(history, show=True):
    """
    同时画 loss 和 accuracy 两张图（上下两个子图）。

    history: dict，键名约定：
        - "train_loss", "val_loss"（可选）
        - "train_acc",  "val_acc"  （可选）

    如果某一类不存在（比如没 val_acc），就只画存在的那条。
    """
    train_loss = history.get("train_loss", None)
    train_acc = history.get("train_acc", None)

    if train_loss is None and train_acc is None:
        raise ValueError("history 至少需要包含 'train_loss' 或 'train_acc' 之一")

    epochs_loss = None
    epochs_acc = None

    if train_loss is not None:
        epochs_loss = np.arange(1, len(train_loss) + 1)
    if train_acc is not None:
        epochs_acc = np.arange(1, len(train_acc) + 1)

    fig, axes = plt.subplots(2, 1, figsize=(6, 8))
    ax_loss, ax_acc = axes

    # Loss
    if train_loss is not None:
        ax_loss.plot(epochs_loss, history["train_loss"], label="train_loss")
        if "val_loss" in history:
            ax_loss.plot(epochs_loss, history["val_loss"], label="val_loss")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.set_title("Loss")
        ax_loss.legend()
        ax_loss.grid(True, linestyle="--", alpha=0.3)
    else:
        ax_loss.set_visible(False)

    # Accuracy
    if train_acc is not None:
        ax_acc.plot(epochs_acc, history["train_acc"], label="train_acc")
        if "val_acc" in history:
            ax_acc.plot(epochs_acc, history["val_acc"], label="val_acc")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy")
        ax_acc.set_title("Accuracy")
        ax_acc.legend()
        ax_acc.grid(True, linestyle="--", alpha=0.3)
    else:
        ax_acc.set_visible(False)

    fig.tight_layout()

    if show:
        plt.show()

    return axes


def plot_metrics_over_steps(
    steps,
    metric_dict,
    xlabel="Step",
    title="Metrics over steps",
    show=True,
):
    """
    通用 metric 曲线绘制函数。

    steps: list/ndarray of x 轴（可以是 step 或 epoch）
    metric_dict: dict，key 是 metric 名，value 是同长度的 list/ndarray。
        例如：
            steps = [1,2,3,...]
            metric_dict = {
                "train_loss": [...],
                "val_loss":   [...],
                "lr":         [...],
            }
    """
    steps = np.asarray(steps)

    fig, ax = plt.subplots()

    for name, values in metric_dict.items():
        values = np.asarray(values)
        if len(values) != len(steps):
            raise ValueError(f"metric '{name}' 长度和 steps 不一致")
        ax.plot(steps, values, label=name)

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Value")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()

    if show:
        plt.show()

    return ax
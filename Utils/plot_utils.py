import matplotlib.pyplot as plt

def plot_loss_curves(history, save_path=None, show=True):
    """
    history: dict，建议结构：
        history["train_loss"] = [ ... ]
        history["val_loss"]   = [ ... ]
        可选:
        history["train_acc"], history["val_acc"]
    """
    epochs = range(1, len(history.get("train_loss", [])) + 1)
    plt.figure()
    if "train_loss" in history:
        plt.plot(epochs, history["train_loss"], label="train_loss")
    if "val_loss" in history:
        plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss curves")
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

def plot_acc_curves(history, save_path=None, show=True):
    epochs = range(1, len(history.get("train_acc", [])) + 1)
    plt.figure()
    if "train_acc" in history:
        plt.plot(epochs, history["train_acc"], label="train_acc")
    if "val_acc" in history:
        plt.plot(epochs, history["val_acc"], label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Accuracy curves")
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()
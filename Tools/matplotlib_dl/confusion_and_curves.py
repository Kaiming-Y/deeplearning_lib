import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve


def plot_confusion_matrix(
    cm,
    class_names=None,
    normalize=False,
    title="Confusion matrix",
    show=True,
    ax=None,
):
    """
    可视化混淆矩阵。

    cm: ndarray, (C, C)，可以是 raw counts 或 normalized
    class_names: list[str] or None
    normalize: 如果 True，会对行做归一化显示比例（如果 cm 还没 normalized）
    """
    cm = np.asarray(cm)

    if normalize:
        with np.errstate(all="ignore"):
            cm_sum = cm.sum(axis=1, keepdims=True)
            cm_sum[cm_sum == 0] = 1.0
            cm = cm.astype(float) / cm_sum

    num_classes = cm.shape[0]

    if ax is None:
        fig, ax = plt.subplots()

    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    plt.colorbar(im, ax=ax)

    tick_marks = np.arange(num_classes)
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    ax.set_xticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(class_names)

    fmt = ".2f" if normalize else "d"
    thresh = cm.max() / 2.0 if cm.size > 0 else 0.5

    for i in range(num_classes):
        for j in range(num_classes):
            value = cm[i, j]
            ax.text(
                j,
                i,
                format(value, fmt),
                ha="center",
                va="center",
                color="white" if value > thresh else "black",
            )

    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    ax.grid(False)

    plt.tight_layout()

    if show:
        plt.show()

    return ax


def plot_roc_curve(
    y_true,
    y_score,
    pos_label=1,
    title="ROC Curve",
    show=True,
    ax=None,
):
    """
    画 ROC 曲线，并在 legend 里标注 AUC。
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=pos_label)
    roc_auc = auc(fpr, tpr)

    if ax is None:
        fig, ax = plt.subplots()

    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0.0, 1.0], [0.0, 1.0], "--", linewidth=1)

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.3)

    if show:
        plt.tight_layout()
        plt.show()

    return ax, roc_auc


def plot_pr_curve(
    y_true,
    y_score,
    pos_label=1,
    title="Precision-Recall Curve",
    show=True,
    ax=None,
):
    """
    画 Precision-Recall 曲线，并返回 PR AUC。
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    if pos_label != 1:
        y_true = (y_true == pos_label).astype(int)

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    # 简单梯形近似作为 PR AUC
    pr_auc = np.trapz(precision[::-1], recall[::-1])

    if ax is None:
        fig, ax = plt.subplots()

    ax.plot(recall, precision, label=f"AP = {pr_auc:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.3)

    if show:
        plt.tight_layout()
        plt.show()

    return ax, pr_auc
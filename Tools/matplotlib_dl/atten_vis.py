# matplotlib_dl/attention_vis.py

import numpy as np
import matplotlib.pyplot as plt


def plot_attention_heatmap(
    attn,
    x_labels=None,
    y_labels=None,
    title="Attention",
    show=True,
    ax=None,
):
    """
    可视化 attention 权重矩阵。

    attn:
        - 形状 (L_q, L_k)
        - 或 (H, L_q, L_k)  -> 会对 head 维做平均
    """
    if hasattr(attn, "detach"):
        A = attn.detach().cpu().numpy()
    else:
        A = np.asarray(attn)

    if A.ndim == 3:
        A = A.mean(axis=0)
    elif A.ndim != 2:
        raise ValueError(f"Expected (L_q,L_k) or (H,L_q,L_k), got {A.shape}")

    L_q, L_k = A.shape

    if ax is None:
        fig, ax = plt.subplots(figsize=(max(4, L_k * 0.3), max(3, L_q * 0.3)))

    im = ax.imshow(A, aspect="auto")

    ax.set_title(title)
    ax.set_xlabel("Key positions")
    ax.set_ylabel("Query positions")

    if x_labels is not None and len(x_labels) == L_k:
        ax.set_xticks(np.arange(L_k))
        ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=8)
    if y_labels is not None and len(y_labels) == L_q:
        ax.set_yticks(np.arange(L_q))
        ax.set_yticklabels(y_labels, fontsize=8)

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()

    if show:
        plt.show()

    return ax
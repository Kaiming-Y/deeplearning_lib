# matplotlib_dl/image_vis.py

import numpy as np
import matplotlib.pyplot as plt


def _to_numpy_image(img):
    """
    支持:
      - (H, W)
      - (H, W, C)
      - (C, H, W)
    转成 (H, W) 或 (H, W, C) 的 numpy 数组。
    """
    if hasattr(img, "detach"):  # torch tensor
        img = img.detach().cpu().numpy()
    else:
        img = np.asarray(img)

    if img.ndim == 2:
        return img
    elif img.ndim == 3:
        if img.shape[0] in (1, 3) and img.shape[0] < img.shape[-1]:
            img = np.transpose(img, (1, 2, 0))
        return img
    else:
        raise ValueError(f"Unsupported image shape: {img.shape}")


def show_single_image(image, title=None, cmap=None, show=True, ax=None):
    """
    显示一张图片。
    """
    img_np = _to_numpy_image(image)

    if ax is None:
        fig, ax = plt.subplots()

    if img_np.ndim == 2:
        ax.imshow(img_np, cmap=cmap)
    else:
        ax.imshow(img_np)

    if title is not None:
        ax.set_title(title)
    ax.axis("off")

    if show:
        plt.show()

    return ax


def show_image_grid(
    images,
    labels=None,
    class_names=None,
    nrows=2,
    ncols=4,
    figsize=(8, 4),
    show=True,
):
    """
    将多张图片以网格形式展示。
    images: (N,H,W) 或 (N,C,H,W)
    """
    if hasattr(images, "detach"):  # torch tensor
        imgs = images.detach().cpu()
    else:
        imgs = np.asarray(images)

    N = len(imgs)
    total_slots = nrows * ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.array(axes).reshape(-1)

    for i in range(total_slots):
        ax = axes[i]
        ax.axis("off")

        if i >= N:
            continue

        img_np = _to_numpy_image(imgs[i])

        if img_np.ndim == 2:
            ax.imshow(img_np)
        else:
            ax.imshow(img_np)

        title = None
        if labels is not None and i < len(labels):
            lab = int(labels[i])
            if class_names is not None and 0 <= lab < len(class_names):
                title = class_names[lab]
            else:
                title = f"label={lab}"
        if title is not None:
            ax.set_title(title, fontsize=8)

    plt.tight_layout()

    if show:
        plt.show()

    return axes


def show_feature_maps(
    feature_maps,
    ncols=8,
    max_channels=32,
    figsize=(10, 6),
    show=True,
):
    """
    可视化 CNN 某一层的 feature maps（按通道）。
    """
    if hasattr(feature_maps, "detach"):
        fmap = feature_maps.detach().cpu().numpy()
    else:
        fmap = np.asarray(feature_maps)

    if fmap.ndim == 4:  # (N,C,H,W)
        fmap = fmap[0]
    elif fmap.ndim != 3:
        raise ValueError(f"Unsupported feature_maps shape: {fmap.shape}")

    C, H, W = fmap.shape
    C_show = min(C, max_channels)

    nrows = int(np.ceil(C_show / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.array(axes).reshape(-1)

    for i in range(nrows * ncols):
        ax = axes[i]
        ax.axis("off")
        if i >= C_show:
            continue
        fm = fmap[i]
        ax.imshow(fm, interpolation="nearest")
        ax.set_title(f"ch {i}", fontsize=8)

    plt.tight_layout()
    if show:
        plt.show()

    return axes


def show_conv_kernels(
    kernels,
    ncols=8,
    max_kernels=32,
    figsize=(10, 6),
    show=True,
):
    """
    可视化卷积核（filters）。
    """
    if hasattr(kernels, "detach"):
        W = kernels.detach().cpu().numpy()
    else:
        W = np.asarray(kernels)

    if W.ndim != 4:
        raise ValueError(f"Expected (C_out, C_in, kH, kW), got {W.shape}")

    C_out, C_in, kH, kW = W.shape
    C_show = min(C_out, max_kernels)

    nrows = int(np.ceil(C_show / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.array(axes).reshape(-1)

    for i in range(nrows * ncols):
        ax = axes[i]
        ax.axis("off")
        if i >= C_show:
            continue

        kernel = W[i]
        if C_in == 3:
            img = np.transpose(kernel, (1, 2, 0))
        else:
            img = kernel[0]

        ax.imshow(img, interpolation="nearest")
        ax.set_title(f"f {i}", fontsize=8)

    plt.tight_layout()
    if show:
        plt.show()

    return axes
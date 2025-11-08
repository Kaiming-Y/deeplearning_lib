import numpy as np


def add_gaussian_noise(x, std=0.1, rng=None):
    """
    x: ndarray
    在 x 上加零均值高斯噪声。
    """
    if rng is None:
        rng = np.random
    noise = std * rng.randn(*x.shape)
    return x + noise


def masking_noise(x, p=0.3, rng=None):
    """
    Denoising AE 常用: 每个元素以概率 p 被置为 0。
    """
    if rng is None:
        rng = np.random
    mask = (rng.rand(*x.shape) > p).astype(x.dtype)
    return x * mask


def salt_and_pepper_noise(x, p=0.1, rng=None):
    """
    salt-and-pepper 噪声：以概率 p 将像素置为最小/最大值。
    适合 0..1 或 0..255 范围内的图像。
    """
    if rng is None:
        rng = np.random

    x_min = x.min()
    x_max = x.max()

    noisy = x.copy()
    rnd = rng.rand(*x.shape)
    noisy[rnd < p / 2.0] = x_min
    noisy[(rnd >= p / 2.0) & (rnd < p)] = x_max
    return noisy


def corruption_batch(x, mode="gaussian", rng=None, **kwargs):
    """
    批量 corruption 的统一入口。
    mode: "gaussian" / "mask" / "salt_pepper"
    kwargs 会传给对应函数，例如 std/p。
    """
    if mode == "gaussian":
        return add_gaussian_noise(x, rng=rng, **kwargs)
    elif mode == "mask":
        return masking_noise(x, rng=rng, **kwargs)
    elif mode == "salt_pepper":
        return salt_and_pepper_noise(x, rng=rng, **kwargs)
    else:
        raise ValueError(f"Unknown corruption mode: {mode}")
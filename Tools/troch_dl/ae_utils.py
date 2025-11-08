import torch


def add_gaussian_noise(x: torch.Tensor, std: float = 0.1):
    """
    在 x 上加零均值高斯噪声。
    x: Tensor
    std: 标准差
    """
    noise = torch.randn_like(x) * std
    return x + noise


def masking_noise(x: torch.Tensor, p: float = 0.3):
    """
    Denoising Autoencoder 常用的 masking noise：
    以概率 p 将元素置 0。
    """
    mask = (torch.rand_like(x) > p).float()
    return x * mask


def salt_and_pepper_noise(
    x: torch.Tensor,
    p: float = 0.1,
    x_min: float = 0.0,
    x_max: float = 1.0,
):
    """
    Salt-and-pepper 噪声：以概率 p 将元素置为最小/最大值。
    默认假设 x 在 [0,1]，你可以改 x_min/x_max。
    """
    noisy = x.clone()
    rnd = torch.rand_like(x)

    # 一半变成最小值，一半变成最大值
    noisy[rnd < p / 2.0] = x_min
    noisy[(rnd >= p / 2.0) & (rnd < p)] = x_max
    return noisy


def corruption_batch(
    x: torch.Tensor,
    mode: str = "gaussian",
    **kwargs,
):
    """
    批量 corruption 统一接口。
    mode: "gaussian" / "mask" / "salt_pepper"
    kwargs 将传给对应函数（如 std/p）。
    """
    if mode == "gaussian":
        return add_gaussian_noise(x, **kwargs)
    elif mode == "mask":
        return masking_noise(x, **kwargs)
    elif mode == "salt_pepper":
        return salt_and_pepper_noise(x, **kwargs)
    else:
        raise ValueError(f"Unknown corruption mode: {mode}")
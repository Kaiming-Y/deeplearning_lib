# ============================================================
# vae_loss.py
# ============================================================
import numpy as np

def mse_loss(pred, target, reduction="mean"):
    """
    Mean Squared Error loss.
    pred, target: same shape
    """
    loss = (pred - target) ** 2
    if reduction == "mean":
        return np.mean(loss)
    elif reduction == "sum":
        return np.sum(loss)
    elif reduction == "none":
        return loss
    else:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")

def vae_loss(recon_x, x, mu, logvar, recon_weight=1.0, kld_weight=1.0):
    """
    VAE 损失 = 重构误差 + KL 散度
    recon_x:  重构结果
    x:        原始输入
    mu:       encoder 输出的均值 (N, latent_dim)
    logvar:   encoder 输出的 log(variance) (N, latent_dim)
    """
    # 重构误差（用 MSE 或 BCE 都可以，这里用 MSE）
    recon = mse_loss(recon_x, x, reduction="mean")

    # KL(N(mu, sigma^2) || N(0,1)) = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    kld_element = 1 + logvar - mu ** 2 - np.exp(logvar)
    kld = -0.5 * np.sum(kld_element, axis=1).mean()

    return recon_weight * recon + kld_weight * kld
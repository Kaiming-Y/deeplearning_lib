import torch
import random
import numpy as np

def set_seed(seed: int = 42):
    """
    设置 Python / NumPy / Torch 的随机种子。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        try:
            torch.mps.manual_seed(seed)  # 部分版本可能没有这个函数，忽略也没问题
        except Exception:
            pass


def get_device(prefer_mps: bool = True):
    """
    根据当前环境返回 torch.device。
    Mac 上优先使用 mps，其次 cuda，最后 cpu。
    """
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def to_device(tensor, device=None):
    if device is None:
        device = get_device()
    return tensor.to(device)


def model_to_device(model, device=None):
    if device is None:
        device = get_device()
    return model.to(device)


def tensor_info(tensor, name: str = "tensor"):
    print(f"{name}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}, device={tensor.device}")
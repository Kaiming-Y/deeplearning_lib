import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
import torchvision
import torchvision.transforms as T
from typing import Tuple, Optional


def create_tensor_dataset_dataloaders(
    X: torch.Tensor,
    y: Optional[torch.Tensor] = None,
    batch_size: int = 32,
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Tuple[DataLoader, Optional[DataLoader], Optional[DataLoader]]:
    """
    通用：把 X (和 y) 包成 TensorDataset，然后划分 train/val(/test) 并给 DataLoader。

    返回: (train_loader, val_loader, test_loader)
    其中 val/test 可能为 None（如果相应 ratio 为 0）
    """
    if y is None:
        dataset = TensorDataset(X)
    else:
        dataset = TensorDataset(X, y)

    n_total = len(dataset)
    n_test = int(n_total * test_ratio)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val - n_test

    splits = [n_train, n_val, n_test]
    # 去掉为 0 的段
    non_zero_splits = [s for s in splits if s > 0]
    subsets = random_split(dataset, non_zero_splits)

    train_ds = subsets[0]
    val_ds = None
    test_ds = None

    idx = 1
    if n_val > 0:
        val_ds = subsets[idx]
        idx += 1
    if n_test > 0:
        test_ds = subsets[idx]

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=pin_memory
    )

    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory
        )

    test_loader = None
    if test_ds is not None:
        test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory
        )

    return train_loader, val_loader, test_loader


def get_cifar10_loaders(
    data_root: str,
    batch_size: int = 128,
    val_ratio: float = 0.1,
    num_workers: int = 2,
    pin_memory: bool = True,
    augment: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    快速获得 CIFAR-10 的 train/val/test DataLoader。
    augment=True 时，对 train 集进行标准 data augmentation。
    """
    # 标准化参数是 CIFAR-10 官方统计的 mean/std
    normalize = T.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616),
    )

    if augment:
        train_transform = T.Compose([
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            normalize,
        ])
    else:
        train_transform = T.Compose([
            T.ToTensor(),
            normalize,
        ])

    test_transform = T.Compose([
        T.ToTensor(),
        normalize,
    ])

    train_full = torchvision.datasets.CIFAR10(
        root=data_root, train=True, download=True, transform=train_transform
    )
    test_ds = torchvision.datasets.CIFAR10(
        root=data_root, train=False, download=True, transform=test_transform
    )

    n_total = len(train_full)
    n_train = int(n_total * (1.0 - val_ratio))
    n_val = n_total - n_train
    train_ds, val_ds = random_split(train_full, [n_train, n_val])

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )

    return train_loader, val_loader, test_loader


def get_mnist_loaders(
    data_root: str,
    batch_size: int = 128,
    val_ratio: float = 0.1,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    备用：MNIST 的 train/val/test DataLoader。
    """
    transform = T.ToTensor()

    train_full = torchvision.datasets.MNIST(
        root=data_root, train=True, download=True, transform=transform
    )
    test_ds = torchvision.datasets.MNIST(
        root=data_root, train=False, download=True, transform=transform
    )

    n_total = len(train_full)
    n_train = int(n_total * (1.0 - val_ratio))
    n_val = n_total - n_train
    train_ds, val_ds = random_split(train_full, [n_train, n_val])

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )

    return train_loader, val_loader, test_loader
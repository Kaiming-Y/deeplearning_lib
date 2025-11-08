# train/dataset_utils.py
import torch
from torch.utils.data import Dataset, DataLoader

# ============================
# 1. 序列分类 Toy 数据集
# ============================
class ToySequenceClassificationDataset(Dataset):
    """
    人造序列分类任务：
    X: (N, T, D)
    y: (N,) in {0,1}
    规则：若序列元素和 > 0 → label=1，否则 0
    """
    def __init__(self, num_samples=2000, seq_len=10, input_dim=4):
        super().__init__()
        self.X = torch.randn(num_samples, seq_len, input_dim)
        self.y = (self.X.sum(dim=(1, 2)) > 0).long()

    def __len__(self):
        return self.X.size(0)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def get_classification_loaders(batch_size=32, seq_len=10, input_dim=4):
    train_ds = ToySequenceClassificationDataset(2000, seq_len, input_dim)
    val_ds   = ToySequenceClassificationDataset(400,  seq_len, input_dim)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


# ============================
# 2. 序列标注 Toy 数据集
# ============================
class ToySequenceTaggingDataset(Dataset):
    """
    序列标注：
    为简单起见，这里每个时间步单独分类：
    tag_t = argmax(x_t 的前两维之和是否 > 0)
    """
    def __init__(self, num_samples=2000, seq_len=10, input_dim=4, num_tags=2):
        super().__init__()
        self.X = torch.randn(num_samples, seq_len, input_dim)
        # 简单规则生成标签
        s = self.X[:, :, 0] + self.X[:, :, 1]  # (N,T)
        self.y = (s > 0).long()  # (N,T) in {0,1}
        self.num_tags = num_tags

    def __len__(self):
        return self.X.size(0)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def get_tagger_loaders(batch_size=32, seq_len=10, input_dim=4):
    train_ds = ToySequenceTaggingDataset(2000, seq_len, input_dim)
    val_ds   = ToySequenceTaggingDataset(400,  seq_len, input_dim)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


# ============================
# 3. 语言模型 Toy 数据集
# ============================
class ToyLanguageModelingDataset(Dataset):
    """
    简单字符/词 ID 语言模型：
    - 随机生成 token 序列
    - input: x[:, :-1]
    - target: x[:, 1:]
    """
    def __init__(self, num_samples=2000, seq_len=20, vocab_size=1000):
        super().__init__()
        self.vocab_size = vocab_size
        # 序列长度为 seq_len+1，方便切成 input / target
        self.data = torch.randint(low=0, high=vocab_size, size=(num_samples, seq_len + 1))

    def __len__(self):
        return self.data.size(0)

    def __getitem__(self, idx):
        seq = self.data[idx]          # (seq_len+1,)
        x = seq[:-1]                  # (seq_len,)
        y = seq[1:]                   # (seq_len,)
        return x, y


def get_lm_loaders(batch_size=32, seq_len=20, vocab_size=1000):
    train_ds = ToyLanguageModelingDataset(2000, seq_len, vocab_size)
    val_ds   = ToyLanguageModelingDataset(400,  seq_len, vocab_size)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader
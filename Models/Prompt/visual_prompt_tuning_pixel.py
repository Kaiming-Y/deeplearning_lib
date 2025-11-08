# file: visual_prompt_tuning_pixel.py
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision
import torchvision.models as models
import torch.nn.functional as F
import random
import math
from sklearn.metrics import accuracy_score

SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 64
PATCH  = 16  # Δ-patch 的边长（左上角区域）
BATCH  = 64
EPOCHS_BASELINE = 6
EPOCHS_PROMPT   = 10
N_PER_CLASS = 400  # 每个类的样本数（总 800）

# -------- 1) 合成数据集：红/蓝 × 方/圆，共 4 种组合；我们做二分类（颜色：红=1, 蓝=0） --------
def draw_circle(img, cx, cy, r, color):
    H, W = img.shape[1], img.shape[2]
    y, x = np.ogrid[:H, :W]
    mask = (x - cx)**2 + (y - cy)**2 <= r*r
    img[:, mask] = np.array(color).reshape(3,1)  # color in [0,1]
    return img

def draw_square(img, x0, y0, side, color):
    img[:, y0:y0+side, x0:x0+side] = np.array(color).reshape(3,1)
    return img

class ToyColorDataset(Dataset):
    # label: 0=blue, 1=red
    def __init__(self, n_per_class=400, img_size=64, noise=0.05):
        super().__init__()
        self.X, self.y = [], []
        for lab, color in [(0, (0.1,0.1,0.9)), (1, (0.9,0.1,0.1))]:  # 蓝 / 红
            for _ in range(n_per_class):
                img = np.zeros((3, img_size, img_size), dtype=np.float32)
                # 背景浅灰 + 噪声
                img += 0.2 + 0.05*np.random.randn(*img.shape).astype(np.float32)
                # 随机形状 + 随机位置
                shape = random.choice(["square", "circle"])
                sz = random.randint(img_size//6, img_size//3)
                x0 = random.randint(2, img_size - sz - 2)
                y0 = random.randint(2, img_size - sz - 2)
                if shape == "square":
                    img = draw_square(img, x0, y0, sz, color)
                else:
                    r = sz//2
                    img = draw_circle(img, x0+r, y0+r, r, color)
                img = np.clip(img, 0, 1)
                self.X.append(img)
                self.y.append(lab)
        self.X = np.stack(self.X)  # [N,3,H,W]
        self.y = np.array(self.y, dtype=np.int64)

    def __len__(self): return len(self.y)
    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx])
        y = int(self.y[idx])
        return x, y

ds = ToyColorDataset(n_per_class=N_PER_CLASS, img_size=IMG_SIZE)
n_total = len(ds)
n_train = int(0.8 * n_total)
n_val   = n_total - n_train
train_ds, val_ds = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(SEED))

train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=0)

# -------- 2) 冻结骨干特征提取（优先用 ImageNet 预训练；若离线失败则用随机初始化） --------
def build_backbone():
    try:
        weights = models.ResNet18_Weights.DEFAULT
        net = models.resnet18(weights=weights)
    except Exception as e:
        print("[WARN] Using randomly initialized ResNet18 (no weights available):", e)
        net = models.resnet18(weights=None)
    # 去掉分类层，只保留到全局池化前
    modules = list(net.children())[:-1]  # 最后是 AdaptiveAvgPool2d -> [B,512,1,1]
    backbone = nn.Sequential(*modules)
    for p in backbone.parameters():
        p.requires_grad = False
    return backbone

backbone = build_backbone().to(DEVICE)
FEAT_DIM = 512

# 标准化（按 ImageNet 统计值）
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1).to(DEVICE)
IMNET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1).to(DEVICE)

@torch.no_grad()
def extract_feat(x):
    x = (x.to(DEVICE) - IMNET_MEAN) / IMNET_STD
    f = backbone(x)           # [B,512,1,1]
    f = f.view(f.size(0), -1) # [B,512]
    return f

# -------- 3) 线性探针基线（不带 Δ-patch） --------
class LinearHead(nn.Module):
    def __init__(self, in_dim=FEAT_DIM, n_classes=2):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)
    def forward(self, f):
        return self.fc(f)

def train_linear_probe(epochs=6):
    head = LinearHead().to(DEVICE)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    best = (0.0, None)
    for ep in range(1, epochs+1):
        head.train()
        for x, y in train_loader:
            with torch.no_grad():
                f = extract_feat(x)
            logits = head(f)
            loss = F.cross_entropy(logits, y.to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
        # val
        head.eval()
        ys, ps = [], []
        with torch.no_grad():
            for x, y in val_loader:
                f = extract_feat(x)
                p = head(f).argmax(1).cpu().numpy().tolist()
                ys += y.numpy().tolist(); ps += p
        acc = accuracy_score(ys, ps)
        print(f"[LinearProbe] epoch {ep}/{epochs} acc={acc:.4f}")
        if acc > best[0]: best = (acc, head.state_dict())
    head.load_state_dict(best[1])
    print(f"[LinearProbe] best_acc={best[0]:.4f}")
    return head, best[0]

# -------- 4) Δ-patch 视觉 prompt：只训练 Δ 和 线性头，主干冻结 --------
class VisualPrompt(nn.Module):
    def __init__(self, patch_size=PATCH):
        super().__init__()
        self.patch_size = patch_size
        # 初始化为 0，使开始时不改变输入
        self.delta = nn.Parameter(torch.zeros(1, 3, patch_size, patch_size))

    def apply(self, x):
        # x: [B,3,H,W] in [0,1]
        x = x.clone()
        ph, pw = self.patch_size, self.patch_size
        x[:, :, 0:ph, 0:pw] = torch.clamp(x[:, :, 0:ph, 0:pw] + self.delta, 0.0, 1.0)
        return x

class PromptedHead(nn.Module):
    def __init__(self, in_dim=FEAT_DIM, n_classes=2, patch_size=PATCH):
        super().__init__()
        self.prompt = VisualPrompt(patch_size)
        self.fc = nn.Linear(in_dim, n_classes)

    def forward(self, x):
        x = self.prompt.apply(x)
        x = (x - IMNET_MEAN) / IMNET_STD
        with torch.no_grad():
            f = backbone(x)      # 冻结主干
            f = f.view(f.size(0), -1)
        return self.fc(f)

def train_with_prompt(epochs=10):
    model = PromptedHead().to(DEVICE)
    # 只训练 Δ 和 线性头
    params = list(model.parameters())  # 其中包含 prompt.delta & fc
    opt = torch.optim.Adam(params, lr=2e-3)
    best = (0.0, None)
    for ep in range(1, epochs+1):
        model.train()
        for x, y in train_loader:
            logits = model(x.to(DEVICE))
            loss = F.cross_entropy(logits, y.to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
        # val
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for x, y in val_loader:
                p = model(x.to(DEVICE)).argmax(1).cpu().numpy().tolist()
                ys += y.numpy().tolist(); ps += p
        acc = accuracy_score(ys, ps)
        print(f"[PromptΔ] epoch {ep}/{epochs} acc={acc:.4f}")
        if acc > best[0]: best = (acc, model.state_dict())
    model.load_state_dict(best[1])
    print(f"[PromptΔ] best_acc={best[0]:.4f}")
    return model, best[0]

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    head, acc_lin = train_linear_probe(EPOCHS_BASELINE)
    model, acc_prm = train_with_prompt(EPOCHS_PROMPT)
    print(f"\n=== Summary ===\nLinear Probe acc: {acc_lin:.4f}\nPrompt Δ + Head acc: {acc_prm:.4f}")
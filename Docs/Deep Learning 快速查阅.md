# **Deep Learning 快速查阅手册**



下面是**替换你文档第 1 节**的完整内容（已把“张量操作大全”无缝并入）。直接复制到你的 Markdown 即可。



------



# **1) 张量基础 + 操作（PyTorch & NumPy 对照）**

> 覆盖创建 / 形状变换 / 索引与收集-散射 / 广播 / 归约与排序 / 线代 / 随机 / 类型与设备 / 内存与就地操作

> 仅用：**torch / numpy**（必要处点到 torchvision / F）

```
import numpy as np
import torch
```



## **A. 创建与基本属性**



```python
# 直接创建
t = torch.tensor([[1., 2.],[3., 4.]], dtype=torch.float32, device='cpu', requires_grad=False)
t.shape, t.dtype, t.device, t.requires_grad

# 常见工厂
torch.zeros(2,3); torch.ones((2,3)); torch.full((2,3), 7.)
torch.arange(0, 6).reshape(2,3)
torch.linspace(0., 1., steps=5); torch.logspace(0., 3., steps=4)   # 10^0..10^3
torch.eye(4); torch.tril(torch.ones(4,4)); torch.triu(torch.ones(4,4))
torch.empty(2,3)                             # 未初始化
torch.zeros_like(t); torch.randn_like(t)

# 随机
torch.rand(2,3)                              # U(0,1)
torch.randn(2,3)                             # N(0,1)
torch.randint(0, 10, (2,3))
torch.randperm(10)

# NumPy 互转（共享内存 / 复制）
a = np.asarray([[1,2],[3,4]], dtype=np.float32)
t_from_np = torch.from_numpy(a)              # 共享底层内存（CPU 张量）
a_from_t  = t_from_np.numpy()                # 共享底层内存
# GPU 张量需 .cpu().numpy() 复制到 CPU
```

**可复现随机性：**

```python
import random
seed=42
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```



------





## **B. 形状与维度变换（view/reshape/permute/…）**



```python
x = torch.arange(12).float()        # (12,)
x_2x6 = x.view(2,6)                 # 需连续内存；不安全时改用 reshape
x_3x4 = x.reshape(3,4)
flat   = x_3x4.flatten()            # 从任意维展平 → (12,)

# 交换/移动维度
y  = torch.randn(2, 3, 4)           # (B=2, C=3, T=4)
y_t = y.transpose(1, 2)             # 交换两个维度 → (2,4,3)
y_p = y.permute(0, 2, 1)            # 任意重排 → (2,4,3)
y_m = torch.movedim(y, 2, 0)        # 把 dim=2 移到前面 → (4,2,3)
y_s = y.swapaxes(1, 2)              # 等价于 transpose(1,2)

# 插入/去除维度
y_u0 = y.unsqueeze(0)               # (1,2,3,4)
y_u_ = y.unsqueeze(-1)              # (2,3,4,1)
y_sq = y_u_.squeeze(-1)             # 回到 (2,3,4)
# 指定维不是 1 时，squeeze(dim) 不生效

# 连续内存与步长
y.is_contiguous()
y_c = y_p.contiguous()              # 获得连续内存以支持 view
y.stride()                          # 步长（性能排查）
```



------





## **C. 扩展 / 重复（expand / repeat / tile / repeat_interleave）**



```python
v = torch.tensor([1,2,3])           # (3,)

# 广播视图：不复制数据（只读形状扩展）
V = v.unsqueeze(0).expand(4, -1)    # (4,3), -1 表示保持该维不变

# 实际复制内存
R = v.repeat(4, 1)                  # (4,3)
T = torch.tile(v, (4, 2))           # (12,) 或二维，视上下文

# 元素级重复
w = torch.tensor([10,20,30])
torch.repeat_interleave(w, repeats=torch.tensor([1,2,3]))  # → [10,20,20,30,30,30]
```

> 经验：**能 expand 就不要 repeat**（节省内存）；但某些算子需要真实存储再用 repeat/tile。



------





## **D. 拼接 / 叠堆 / 拆分（cat / stack / split / chunk）**



```python
a = torch.randn(2, 3); b = torch.randn(2, 3)

ab_cat0  = torch.cat([a, b], dim=0)     # (4,3)
ab_cat1  = torch.cat([a, b], dim=1)     # (2,6)
ab_stack = torch.stack([a, b], dim=0)   # (2,2,3) 新增一维

x = torch.arange(10)
s1, s2, s3 = torch.split(x, [2, 5, 3])  # 指定每块大小
c1, c2     = torch.chunk(x, chunks=2, dim=0) # 等分两块
```



------





## **E. 索引 / 掩码 / 收集-散射（indexing / gather / scatter）**

**基础与布尔掩码**

```python
t = torch.arange(12).reshape(3,4)      # [[0..3],[4..7],[8..11]]
t[0, 2]                                # 2
t[:, 1:]                               # 切片
mask = t % 2 == 0
even = t[mask]                         # 选偶数
t2 = torch.where(t>5, t, -torch.ones_like(t))   # 条件选择
```

**高级索引（产生拷贝）**

```
rows = torch.tensor([0,2])
cols = torch.tensor([1,3])
picked = t[rows.unsqueeze(1), cols]    # 形状对齐后取元素
```

**index_select / take / nonzero / where**

```
idx = torch.tensor([2,0,1])
torch.index_select(t, dim=0, index=idx)      # 重排行
flat_take = torch.take(t, torch.tensor([0,5,11]))  # 线性下标
nz  = torch.nonzero(t>8, as_tuple=True)      # 各维索引元组
pos = torch.where(t>8)                       # 等价写法
```

**gather / take_along_dim（配合 topk/argsort）**

```
scores = torch.randn(5, 10)
topv, topi = torch.topk(scores, k=3, dim=1)  # (5,3)
picked2 = torch.gather(scores, 1, topi)      # == topv
```

**scatter_/scatter_add_/put_along_dim（写入）**

```
out = torch.zeros(3, 5)
idx = torch.tensor([[0,2,4],[1,3,0],[4,2,1]])
val = torch.ones(3, 3)
out.scatter_(dim=1, index=idx, src=val)      # 按 index 覆盖写入

out2 = torch.zeros(3, 5)
out2.scatter_add_(1, idx, val)               # 相同位置累加

torch.put_along_dim(out2, idx, val, dim=1)   # 沿维度写入（覆盖）
```

**掩码写入**

```
x = torch.arange(6.).reshape(2,3)
x.masked_fill_(x>2, -1.)                     # 原地写入
src = torch.tensor([9., 9., 9.])
x.masked_scatter_(x<0, src)                  # 按掩码把 src 写回
```



------





## **F. 广播（broadcasting）规则与技巧**





**规则**：从后往前比对维度，两个维度相等或其中有 1 才能广播；最终结果维度取较大者。缺失维度视作 1。

```
a = torch.randn(3, 1, 5)
b = torch.randn(   4, 1)     # 等价于 (1,4,1)
c = a + b                    # → (3,4,5)

# 对齐技巧：unsqueeze / None / expand
w = torch.randn(64)          # (64,)
X = torch.randn(32, 64)      # (32,64)
Y = X * w                    # 自动广播

w2 = w.unsqueeze(0).expand_as(X)    # (1,64)->(32,64)
```



------





## **G. 归约 / 排序 / 唯一值**



```
x = torch.tensor([[1.,2.,3.],[4.,5.,6.]])

x.sum(); x.sum(dim=0, keepdim=True)
x.mean(dim=1); x.std(dim=None, unbiased=False)
x.min(dim=1), x.max(dim=1)
x.argmin(dim=1), x.argmax(dim=1)

# 布尔归约
b = x>3
b.any(dim=None), b.all(dim=1)

# 累积与差分
torch.cumsum(x, dim=1); torch.cumprod(x, dim=1)
torch.diff(x, dim=1, prepend=torch.zeros_like(x[:, :1]))

# 排序/TopK
vals, idx = torch.sort(x, dim=1, descending=True)
topv, topi = torch.topk(x, k=2, dim=1)
ai = torch.argsort(x, dim=1)

# 唯一与计数
u, inv = torch.unique(torch.tensor([1,2,1,3,2,1]),
                      sorted=True, return_inverse=True)
cnt = torch.bincount(torch.tensor([2,0,1,1,2,2]), minlength=4)
```



------





## **H. 线性代数（torch / torch.linalg）**



```python
A = torch.randn(4, 4)
b = torch.randn(4)
X = torch.randn(8, 16, 32)
W = torch.randn(8, 32, 10)

# 乘法族
A @ b                 # mv
A @ A                 # mm
torch.mm(A, A)        # mm
torch.bmm(X, W)       # 批量 mm → (8,16,10)
torch.einsum('bik,bkj->bij', X, W)  # 爱因斯坦求和
torch.tensordot(X, W, dims=([2],[1])) # 指定维张量点积
torch.outer(b, b)     # 外积 → (4,4)
torch.cross(b[:3], b[:3])           # 3D 叉乘

# 范数
torch.norm(A)                                 # Fro/2范
torch.linalg.vector_norm(b, ord=2)            # 向量范
torch.linalg.matrix_norm(A, ord='fro')        # 矩阵范

# 分解与求解
torch.linalg.inv(A)                            # 逆（谨慎）
torch.linalg.pinv(A)                           # 伪逆
torch.linalg.solve(A, b)                       # Ax=b 解
torch.linalg.lstsq(A, b).solution              # 最小二乘
L = torch.linalg.cholesky(A @ A.T + 1e-3*torch.eye(4))
Q, R = torch.linalg.qr(A)
U, S, Vh = torch.linalg.svd(A)
eigvals, eigvecs = torch.linalg.eig(A)         # 复数返回
```



------





## **I. 概率与采样（简明）**



```
# 简单采样
idx = torch.multinomial(input=torch.tensor([0.1,0.2,0.7]),
                        num_samples=5, replacement=True)

# 分布模块（常用于噪声、重参数化）
from torch.distributions import Normal, Categorical
normal = Normal(loc=torch.zeros(3), scale=torch.ones(3))
z = normal.rsample()   # 可回传梯度（重参数化）
cat = Categorical(probs=torch.tensor([0.2,0.8]))
s = cat.sample((10,))  # 10 次离散抽样
```



------





## **J. 类型 / 设备 / 混合精度**



```
x = torch.randn(2,3)
x.float(); x.double(); x.long(); x.bool()      # 类型快捷
x = x.to(dtype=torch.float16,
         device='cuda' if torch.cuda.is_available() else 'cpu')

from torch.cuda.amp import autocast
with autocast(enabled=torch.cuda.is_available()):
    y = (x @ x.T).sum()
```



------





## **K. 内存与性能要点**



```
# 1) 原地（in-place）操作会带下划线：慎用以免破坏计算图
x = torch.ones(3, requires_grad=True)
x.add_(2.0)                    # in-place；影响需要梯度的值要小心

# 2) 避免不必要的拷贝
y = x.reshape(-1)              # 优先 reshape/view
z = x.clone()                  # 确实需要拷贝时

# 3) DataLoader 性能：pin_memory + non_blocking
# x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)

# 4) 推理加速
with torch.inference_mode():   # 比 no_grad 更快，禁止写入 .grad
    pred = x * 2
```



------





## **L. 实用片段（可直接复用）**





**1）把 (B, C, H, W) 展平到 (B, C·H·W)**

```
x = torch.randn(32, 64, 7, 7)
x_flat = x.flatten(1)          # 从 dim=1 开始展平 → (32, 3136)
```

**2）不等长序列 pack/pad（RNN 常用）**

```
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

seqs = [torch.randn(5, 40), torch.randn(3, 40), torch.randn(4, 40)]   # (T_i, D)
lens = torch.tensor([5,3,4])
padded = pad_sequence(seqs, batch_first=True)  # (B=3, T_max=5, D=40)
packed = pack_padded_sequence(padded, lengths=lens, batch_first=True, enforce_sorted=False)
# rnn_out, _ = rnn(packed)
# out_padded, out_lens = pad_packed_sequence(rnn_out, batch_first=True)
```

**3）按分位数裁剪（鲁棒训练）**

```
g = torch.randn(1000)
lo, hi = torch.quantile(g, torch.tensor([0.01, 0.99]))
g_clip = g.clamp(lo, hi)
```

**4）Top-K 过滤后再归一化（采样前）**

```
logits = torch.randn(1, 1000)
topv, topi = torch.topk(logits, k=50, dim=-1)
mask = torch.full_like(logits, float('-inf'))
mask.scatter_(1, topi, topv)
probs = mask.softmax(dim=-1)
```

**5）einsum 实现带权和：y[b,i] = sum_j x[b,i,j]\*w[j]**

```
x = torch.randn(8, 16, 32)
w = torch.randn(32)
y = torch.einsum('bij,j->bi', x, w)
```



------





## **M. 函数名速查（按主题）**





- **形状**：view / reshape / flatten / transpose / permute / movedim / swapaxes / squeeze / unsqueeze / contiguous / stride
- **扩展/重复**：expand / expand_as / repeat / tile / repeat_interleave
- **拼拆**：cat / stack / split / tensor_split / chunk
- **索引**：index_select / take / nonzero / where / gather / take_along_dim / scatter_ / scatter_add_ / put_along_dim / masked_select / masked_fill_ / masked_scatter_
- **广播**：规则 + unsqueeze / expand
- **归约**：sum / mean / prod / min/argmin / max/argmax / amax/amin / any / all / cumsum / cumprod / diff
- **排序**：sort / argsort / topk / kthvalue / unique / unique_consecutive / bincount / histogram
- **线代**：@ / mm / mv / bmm / outer / cross / tensordot / einsum / linalg.{norm,inv,pinv,solve,lstsq,svd,qr,cholesky,eig}
- **随机**：rand / randn / randint / randperm / multinomial / distributions.*
- **类型/设备**：to / float/double/half/long/bool / cuda / cpu
- **就地操作**：*_ / add_/sub_/mul_/div_ / clamp_ / relu_ / ...





------



# **2) Autograd / 训练基本范式（PyTorch）**



```
import torch
x = torch.randn(5, requires_grad=True)
y = (x**2).sum()               # 标量
y.backward()
x.grad                        # 梯度

with torch.no_grad():         # 推理/评估时关闭梯度
    y_pred = x * 2
torch.set_grad_enabled(False) # 等价控制
```



------





# **3) 常用激活 / 正则化 / 初始化**



```
import torch.nn as nn
act = nn.ReLU()               # 也有 nn.LeakyReLU, nn.GELU, nn.Sigmoid, nn.Tanh
norm1d = nn.BatchNorm1d(128)
norm2d = nn.BatchNorm2d(64)
drop = nn.Dropout(p=0.5)

import torch.nn.init as init
m = nn.Linear(256, 128)
init.kaiming_normal_(m.weight, nonlinearity='relu')
init.constant_(m.bias, 0.0)
```



------





# **4) 常用层（全连接 / 卷积 / 池化 / 上采样）**



```
import torch.nn as nn
fc = nn.Linear(784, 10)

conv = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding=1)
pool = nn.MaxPool2d(kernel_size=2, stride=2)
avgp = nn.AdaptiveAvgPool2d((1,1))        # 自适应到 (H=1,W=1)
ups  = nn.Upsample(scale_factor=2, mode='nearest')  # 或 bilinear

# 前向小例子
x = torch.randn(8, 3, 32, 32)
y = pool(torch.relu(conv(x)))             # (8,64,16,16)
g = avgp(y).flatten(1)                    # (8,64)
```



------





# **5) RNN / LSTM / GRU（最小样例）**



```
import torch, torch.nn as nn

rnn = nn.LSTM(input_size=40, hidden_size=128, num_layers=2, batch_first=True, bidirectional=False)
x = torch.randn(32, 100, 40)  # (B,T,D)
out, (h_n, c_n) = rnn(x)      # out:(B,T,128), h_n:(2,B,128)
```



------





# **6) Transformer（Encoder 最小块）**



```
import torch, torch.nn as nn

emb = nn.Linear(64, 64)
enc_layer = nn.TransformerEncoderLayer(d_model=64, nhead=8, dim_feedforward=256, batch_first=True)
encoder = nn.TransformerEncoder(enc_layer, num_layers=2)

x = torch.randn(16, 50, 64)       # (B,T,D)
y = encoder(emb(x))               # (B,T,64)
```



------





# **7) 损失函数（分类/回归/对比）**



```
import torch.nn as nn, torch

# 分类
ce = nn.CrossEntropyLoss()         # 输入(logits): (B,C), 目标: (B,)
logits = torch.randn(32, 10)
target = torch.randint(0, 10, (32,))
loss = ce(logits, target)

# 二分类/多标签（sigmoid）
bce = nn.BCEWithLogitsLoss()
logits = torch.randn(32, 1)
target = torch.randint(0, 2, (32,1)).float()
loss = bce(logits, target)

# 回归
mse = nn.MSELoss(); l1 = nn.L1Loss()
pred = torch.randn(16, 1); y = torch.randn(16, 1)
loss = mse(pred, y)

# 对比学习（余弦距离示例）
a = torch.randn(64, 128); b = torch.randn(64, 128)
cos = nn.CosineEmbeddingLoss()
label = torch.ones(64)             # 相似设为+1
loss = cos(a, b, label)
```



------





# **8) 优化器与学习率调度器**



```
import torch.optim as optim

model = nn.Linear(100, 10)
optimizer = optim.SGD(model.parameters(), lr=1e-2, momentum=0.9, weight_decay=5e-4)
# 其他：optim.Adam(...), AdamW(...), RMSprop(...)

# 调度器
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
# 也可：MultiStepLR, ExponentialLR, CosineAnnealingLR, ReduceLROnPlateau, OneCycleLR

for epoch in range(100):
    # train ...
    scheduler.step()
```



------





# **9) 训练循环（分类最小模板 + AMP）**



```
from torch.cuda.amp import autocast, GradScaler

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = nn.Sequential(nn.Flatten(), nn.Linear(28*28, 10)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scaler = GradScaler()

for epoch in range(5):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=device.type=='cuda'):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)  # 可选
        scaler.step(optimizer)
        scaler.update()

    # eval
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    acc = correct / total
    print(f'E{epoch}: val acc={acc:.4f}')
```



------





# **10) 数据集 / DataLoader / TorchVision**



```
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

# 图像常用变换
tf_train = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),                                 # [0,1]
    transforms.Normalize(mean=[0.485,0.456,0.406],
                         std=[0.229,0.224,0.225]),
])
tf_test = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

train_set = datasets.CIFAR10(root='./data', train=True, transform=tf_train, download=True)
test_set  = datasets.CIFAR10(root='./data', train=False, transform=tf_test, download=True)

train_loader = DataLoader(train_set, batch_size=128, shuffle=True,
                          num_workers=4, pin_memory=True)
val_loader   = DataLoader(test_set, batch_size=256, shuffle=False,
                          num_workers=4, pin_memory=True)
```

自定义 Dataset：

```
class MyDS(Dataset):
    def __init__(self, x, y): self.x, self.y = x, y
    def __len__(self): return len(self.x)
    def __getitem__(self, i): return self.x[i], self.y[i]
```



------





# **11) 保存/加载模型与参数冻结**



```
# 保存/加载权重
torch.save(model.state_dict(), 'model.pth')
model2 = MyModel(...)
model2.load_state_dict(torch.load('model.pth', map_location='cpu'))
model2.eval()

# 冻结参数（特征提取）
for p in backbone.parameters():
    p.requires_grad = False
```



------





# **12) 常用函数速览（torch.nn.functional）**



```
import torch.nn.functional as F

F.relu(x); F.leaky_relu(x); F.gelu(x)
F.softmax(logits, dim=1); F.log_softmax(logits, dim=1)
F.cross_entropy(logits, target)                 # 封装: log_softmax + NLLLoss
F.binary_cross_entropy_with_logits(logits, y)
F.mse_loss(pred, y); F.l1_loss(pred, y)

F.dropout(x, p=0.5, training=model.training)
F.pad(x, (1,1,1,1))                             # (left,right,top,bottom)
F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)

# 卷积/池化（函数式）
F.conv2d(x, weight, bias=None, stride=1, padding=1)
F.max_pool2d(x, 2); F.avg_pool2d(x, 2)
```



------





# **13) 评估指标（手写 + scikit-learn）**



```
import torch
# 准确率（分类）
def accuracy_from_logits(logits, y):
    return (logits.argmax(1) == y).float().mean().item()
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve, precision_recall_curve, average_precision_score

# 二分类 AUC/PR
# y_score: 模型输出的 sigmoid 前的 logits 或者 prob
auc = roc_auc_score(y_true, y_score)
ap  = average_precision_score(y_true, y_score)

cm = confusion_matrix(y_true, y_pred)  # 整数标签
print(classification_report(y_true, y_pred, digits=4))
```



------





# **14) 数据预处理（NumPy / pandas / scikit-learn）**



```
import numpy as np, pandas as pd
df = pd.read_csv('data.csv')
df = df.dropna().reset_index(drop=True)
X = df.drop('label', axis=1).values.astype(np.float32)
y = df['label'].values

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler().fit(X_tr)   # 均值方差归一化
X_tr = scaler.transform(X_tr); X_te = scaler.transform(X_te)
```



------





# **15) SciPy 常用（优化 / 距离 / 统计）**



```
from scipy import optimize, spatial, stats
# 最小化
f = lambda v: (v[0]-1)**2 + (v[1]+2)**2
res = optimize.minimize(f, x0=[0.,0.])

# 距离/相似度
d = spatial.distance.cosine([1,0,0], [0.8,0.2,0])

# 统计检验
tstat, p = stats.ttest_ind(a1, a2, equal_var=False)
```



------





# **16) Matplotlib 最小绘图套路**



```
import matplotlib.pyplot as plt

plt.figure()
plt.plot(train_losses, label='train')
plt.plot(val_losses, label='val')
plt.xlabel('epoch'); plt.ylabel('loss'); plt.legend(); plt.tight_layout(); plt.show()

plt.figure()
plt.imshow(img.permute(1,2,0).cpu().numpy())  # (C,H,W)->(H,W,C)
plt.axis('off'); plt.show()
```



------





# **17) 常见易错点与速修**





- **CrossEntropyLoss** **的** **target** **必须是整型类标**（非 one-hot；不需要先 softmax）。
- **混合精度**：只在 GPU 上启用 autocast；GradScaler 必须 scale().backward() → step() → update()。
- **形状不对**：确认 batch_first、squeeze/unsqueeze 使用是否正确。
- **设备错配**：确保 model、data、loss 都在同一 device。
- **归一化**：ImageNet 预训练常用 mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]。
- **评估模式**：model.eval() + torch.no_grad()；训练回到 model.train()。
- **学习率**：过大先降 10×；weight_decay 对分类线性层常见为 5e-4 ~ 1e-2。
- **view** **与连续内存**：遇到报错用 reshape 或先 .contiguous()。





------





# **18) 最小工程骨架（可直接改名使用）**



```
# train.py
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_loaders(bs=128):
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize([0.1307],[0.3081])])
    tr = datasets.MNIST('./data', train=True,  transform=tf, download=True)
    te = datasets.MNIST('./data', train=False, transform=tf, download=True)
    return (DataLoader(tr, bs, shuffle=True, num_workers=4, pin_memory=True),
            DataLoader(te, 256, shuffle=False, num_workers=4, pin_memory=True))

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28, 256), nn.ReLU(),
            nn.Linear(256, 10)
        )
    def forward(self, x): return self.net(x)

def train_one_epoch(model, loader, opt, scaler, device):
    model.train(); ce = nn.CrossEntropyLoss()
    for x,y in loader:
        x,y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=device.type=='cuda'):
            loss = ce(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update()

@torch.no_grad()
def eval_acc(model, loader, device):
    model.eval(); c=n=0
    for x,y in loader:
        x,y = x.to(device), y.to(device)
        p = model(x).argmax(1)
        c += (p==y).sum().item(); n += y.size(0)
    return c/n

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tr, te = get_loaders()
    model = MLP().to(device)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    for ep in range(5):
        train_one_epoch(model, tr, opt, scaler, device)
        acc = eval_acc(model, te, device)
        print(f'E{ep} acc={acc:.4f}')
    torch.save(model.state_dict(), 'mnist_mlp.pth')

if __name__ == '__main__':
    main()
```



------





# **19) 速查清单（关键词 → API）**



- **形状操作**：view / reshape / flatten / permute / transpose / contiguous / squeeze / unsqueeze / cat / stack / split / chunk / gather / where / topk / argsort / unique
- **数学/统计**：sum / mean / std / var / max / min / clamp / norm / exp / log / softmax / log_softmax / sigmoid / tanh
- **线代**：matmul / bmm / einsum
- **层**：Linear / Conv{1,2,3}d / BatchNorm{1,2,3}d / LayerNorm / Dropout / LSTM / GRU / TransformerEncoderLayer / AdaptiveAvgPool2d
- **损失**：CrossEntropyLoss / BCEWithLogitsLoss / MSELoss / L1Loss / SmoothL1Loss / CosineEmbeddingLoss
- **优化器**：SGD / Adam / AdamW / RMSprop
- **调度**：StepLR / MultiStepLR / ExponentialLR / CosineAnnealingLR / ReduceLROnPlateau / OneCycleLR
- **数据**：Dataset / DataLoader / torchvision.datasets / transforms.Compose / ToTensor / Normalize / Resize / RandomCrop / RandomHorizontalFlip
- **实用**：manual_seed / no_grad / autocast / GradScaler / clip_grad_norm_ / state_dict / load_state_dict / save


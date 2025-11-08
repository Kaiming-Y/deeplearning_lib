# **Losses**



## **1. Regression Losses（回归）**

| **Loss 名称**         | **文件 & 函数**                                          | **典型输入**           | **公式 / 定义**                             | **适用场景 & 备注**                  |
| --------------------- | -------------------------------------------------------- | ---------------------- | ------------------------------------------- | ------------------------------------ |
| **MSE (L2)**          | mse_loss.py → mse_loss(y_pred, y_true)                   | y_pred, y_true: (N, D) | $\frac{1}{N}\sum_i |y_i - \hat y_i|_2^2$    | 最基本回归 loss，梯度简单，常用。    |
| **MAE (L1)**          | mae_loss.py → mae_loss(y_pred, y_true)                   | (N, D)                 | $\frac{1}{N}\sum_i |y_i - \hat y_i|_1$      | 对 outlier 更鲁棒，但导数不连续。    |
| **Smooth L1 / Huber** | smooth_l1_loss.py → smooth_l1_loss(y_pred, y_true, beta) | (N, D)                 | $\begin{cases}\frac{1}{2\beta}x^2,          | x                                    |
| **Log-Cosh**（可选）  | log_cosh_loss.py (自加)                                  | (N, D)                 | $\frac{1}{N}\sum_i \log\cosh(y_i-\hat y_i)$ | 光滑版 L1；梯度类似 tanh，数值稳定。 |



## **2. Classification Losses（分类：Binary & Multi-class）**

### **2.1 Binary Classification（二分类）**

| **Loss 名称**                        | **文件 & 函数**                                              | **典型输入**                        | **公式 / 定义**                                        | **备注**                           |
| ------------------------------------ | ------------------------------------------------------------ | ----------------------------------- | ------------------------------------------------------ | ---------------------------------- |
| **Binary Cross Entropy with logits** | binary_cross_entropy_with_logits.py → binary_cross_entropy_with_logits(logits, y_true) | logits: (N,) or (N,1)，y_true∈{0,1} | $l = \max(x,0) - x y + \log(1+e^{-                     | x                                  |
| **Plain BCE（对概率）**              | 同文件可再写 binary_cross_entropy(p, y_true)                 | p∈(0,1)                             | $-\frac{1}{N}\sum_i[y_i\log p_i + (1-y_i)\log(1-p_i)]$ | 若你已经手动 Sigmoid 后再算 loss。 |
| **Focal Loss（二分类版）**           | focal_loss_binary.py → focal_loss_binary_with_logits(logits, y_true, alpha, gamma) | logits: (N,)，y_true∈{0,1}          | $L=-\alpha_t(1-p_t)^\gamma \log p_t$                   | 解决类别极度不平衡（检测任务）。   |

### **2.2 Multi-class Classification（多分类）**

| **Loss 名称**             | **文件 & 函数**                                              | **典型输入**                | **公式 / 定义**                                              | **备注**                                      |
| ------------------------- | ------------------------------------------------------------ | --------------------------- | ------------------------------------------------------------ | --------------------------------------------- |
| **Softmax Cross Entropy** | cross_entropy_loss.py → cross_entropy_loss(scores, y_true)   | scores: (N,C)，y_true: (N,) | $L=-\frac{1}{N}\sum_i \log\frac{e^{s_{i,y_i}}}{\sum_j e^{s_{i,j}}}$ | 多分类标准 loss，内部用 softmax。             |
| **Label Smoothing CE**    | label_smoothing_ce.py → label_smoothing_cross_entropy(scores, y_true, eps) | scores: (N,C)               | 用平滑标签 $\tilde y = (1-\epsilon)\text{onehot} + \epsilon/C$ 再算 CE | Transformer 中超常见，防止过拟合 + 过度自信。 |



## **3. Margin-based Losses（SVM / 大 margin 分类）**

| **Loss 名称**              | **文件 & 函数**                                              | **输入**      | **公式 / 定义**                                              | **备注**                                   |
| -------------------------- | ------------------------------------------------------------ | ------------- | ------------------------------------------------------------ | ------------------------------------------ |
| **Multiclass Hinge / SVM** | hinge_loss.py → hinge_loss(scores, y_true, delta)            | scores: (N,C) | $L=\frac{1}{N}\sum_i\sum_{j\ne y_i}\max(0, s_{ij}-s_{i,y_i}+\delta)$ | cs231n / 本课讲 linear classifier 时常用。 |
| **Squared Hinge Loss**     | squared_hinge_loss.py → squared_hinge_loss(scores, y_true, delta) | (N,C)         | 在 hinge 基础上再平方：$\max(0, m)^2$                        | 错分样本惩罚更大。                         |



## **4. Segmentation Losses（分割相关）**

| **Loss 名称**               | **文件 & 函数**                                      | **输入**            | **公式 / 定义**       | **备注** |
| --------------------------- | ---------------------------------------------------- | ------------------- | --------------------- | -------- |
| **Dice Loss (Binary)**      | dice_loss_binary.py → dice_loss_binary(pred, target) | pred, target: (N,*) | $\text{Dice}= \frac{2 | P\cap T  |
| **IoU Loss (可选)**         | iou_loss.py                                          | 同上                | $\text{IoU} = \frac{  | P\cap T  |
| **Tversky / Focal Tversky** | tversky_loss.py                                      | α, β 控制 FP/FN     | $\frac{               | PT       |



## **5. Metric Learning / Contrastive Losses（度量学习 & 对比学习）**

| **Loss 名称**                  | **文件 & 函数**                                              | **输入**                  | **公式 / 定义**                                              | **备注**                          |
| ------------------------------ | ------------------------------------------------------------ | ------------------------- | ------------------------------------------------------------ | --------------------------------- |
| **Triplet Loss**               | triplet_loss.py → triplet_loss(anchor, positive, negative, margin) | a,p,n: (N,D)              | $L=\max(0,\ d(a,p)-d(a,n)+m)$                                | 人脸识别 / Deep Metric Learning。 |
| **Contrastive Loss (Siamese)** | contrastive_loss.py → contrastive_loss(x1, x2, y, margin)    | y=1 similar, 0 dissimilar | $L = y d^2 + (1-y)\max(0, m-d)^2$                            | 相似度学习，配合双塔/孪生网络。   |
| **InfoNCE（可选）**            | infonce_loss.py                                              | 常用于自监督              | $L=-\log \frac{\exp(sim(q,k^+)/\tau)}{\sum_j \exp(sim(q,k_j)/\tau)}$ | SimCLR / MoCo 风格自监督。        |



## **6. Generative / Latent-space Losses（生成模型 / 潜变量）**

| **Loss 名称**                  | **文件 & 函数**                                | **输入**               | **公式 / 定义**                             | **备注**                           |
| ------------------------------ | ---------------------------------------------- | ---------------------- | ------------------------------------------- | ---------------------------------- |
| **VAE Loss (Recon + KL)**      | vae_loss.py → vae_loss(recon_x, x, mu, logvar) | recon_x, x, mu, logvar | $L = \text{Recon}(x,\hat x) + \text{KL}(q(z | x)\|p(z))$                         |
| **KL Divergence**              | kl_divergence.py → kl_divergence(p, q)         | p,q: (N,C)             | $\text{KL}(p|q)=\sum p\log\frac{p}{q}$      | 分布拟合 / distillation / VAE 等。 |
| **Perceptual Loss**（可选）    | perceptual_loss.py                             | 用 VGG 提取特征后 MSE  | $L=|\phi(x)-\phi(\hat x)|^2$                | 图像生成更“看起来好看”。           |
| **TV Loss（Total Variation）** | tv_loss.py                                     | 图像                   | 邻域差分的 L1/L2 和                         | 平滑图像、减少噪声。               |

> 如果不考 GAN，这块可以只记：**VAE Loss = Reconstruction + KL**，知道 KL 的公式即可。



## **7. Regularization & Other Losses（正则化与杂项）**

| **名称**                             | **文件 & 函数**                       | **作用 & 公式**                         | **备注**                               |
| ------------------------------------ | ------------------------------------- | --------------------------------------- | -------------------------------------- |
| **L2 Regularization (Weight Decay)** | l2_regularization.py → l2_reg(W, lam) | $R(W)=\lambda|W|_2^2$，直接加到 loss 上 | 相当于对权重施加高斯先验，防止过拟合。 |
| **L1 Regularization**                | l1_regularization.py                  | $R(W)=\lambda|W|_1$                     | 稀疏性，特征选择。                     |
| **Center Loss（可选）**              | center_loss.py                        | 让同类特征靠近类中心                    | 多用于人脸识别，与 softmax CE 一起用。 |
| **Reconstruction Loss (AE)**         | 实际上就是 MSE / BCE                  | mse_loss 或 binary_cross_entropy        | Autoencoder / Denoising AE。           |



## **Quick Map**

- **回归**：mse_loss / smooth_l1_loss
- **普通二分类**：binary_cross_entropy_with_logits
- **普通多分类**：cross_entropy_loss
- **多分类 + Transformer**：label_smoothing_cross_entropy
- **线性分类器 / SVM**：hinge_loss / squared_hinge_loss
- **分割（不平衡）**：dice_loss_binary ± bce
- **度量学习**：triplet_loss / contrastive_loss
- **VAE**：vae_loss（MSE + KL）
- **分布拟合 / 蒸馏**：kl_divergence
- **防过拟合**：主 loss + l2_reg（weight decay）


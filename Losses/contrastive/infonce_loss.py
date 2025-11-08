# ============================================================
# infonce_loss.py
# 自监督：InfoNCE / NT-Xent 对比学习 Loss
# ============================================================
import numpy as np

def cosine_similarity(a, b, axis=-1, eps=1e-12):
    """
    余弦相似度：a·b / (|a||b|)
    a, b: (..., D)
    """
    num = np.sum(a * b, axis=axis)
    den = np.linalg.norm(a, axis=axis) * np.linalg.norm(b, axis=axis) + eps
    return num / den

def infonce_loss(queries, positives, temperature=0.07):
    """
    简单版 InfoNCE / NT-Xent:
    queries: (N, D)
    positives: (N, D) 与 queries 一一对应
    负样本就是 batch 内其他样本
    """
    N, D = queries.shape
    # 归一化方便计算余弦
    q = queries / (np.linalg.norm(queries, axis=1, keepdims=True) + 1e-12)
    k = positives / (np.linalg.norm(positives, axis=1, keepdims=True) + 1e-12)

    # 相似度矩阵 (N, N)
    sim_matrix = q @ k.T  # 余弦相似度
    sim_matrix /= temperature

    # 对角是正样本，行 softmax
    # LogSoftmax + NLL
    # 对每一行 i: -log( exp(sim[i,i]) / sum_j exp(sim[i,j]) )
    sim_shifted = sim_matrix - np.max(sim_matrix, axis=1, keepdims=True)
    exp_sim = np.exp(sim_shifted)
    denom = np.sum(exp_sim, axis=1)
    pos_exp = np.diag(exp_sim)  # (N,)

    loss = -np.log(pos_exp / (denom + 1e-12) + 1e-12)
    return np.mean(loss)
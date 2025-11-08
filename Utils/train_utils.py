# train/train_utils.py
import torch

from .metrics import accuracy, token_accuracy


def zero_grad(model):
    """
    手动清空梯度，配合你自己的 optimizer 使用。
    """
    for p in model.parameters():
        if p.grad is not None:
            p.grad.zero_()


def step_optimizer(optimizer, model):
    """
    从 model 中取 params 和 grads，交给你自己写的 optimizer.step(params, grads)
    """
    params = [p for p in model.parameters()]
    grads  = [p.grad for p in model.parameters()]
    optimizer.step(params, grads)


def train_one_epoch_classification(model, dataloader, loss_fn, optimizer, device="cpu"):
    model.train()
    total_loss, total_acc, total_samples = 0.0, 0.0, 0

    for X, y in dataloader:
        X, y = X.to(device), y.to(device)

        zero_grad(model)
        logits, _ = model(X)         # RNNClassifier.forward 返回 (logits, h_n)
        loss = loss_fn(logits, y)
        loss.backward()
        step_optimizer(optimizer, model)

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        total_acc  += accuracy(logits, y) * batch_size
        total_samples += batch_size

    avg_loss = total_loss / total_samples
    avg_acc  = total_acc / total_samples
    return avg_loss, avg_acc


@torch.no_grad()
def evaluate_classification(model, dataloader, loss_fn, device="cpu"):
    model.eval()
    total_loss, total_acc, total_samples = 0.0, 0.0, 0

    for X, y in dataloader:
        X, y = X.to(device), y.to(device)

        logits, _ = model(X)
        loss = loss_fn(logits, y)

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        total_acc  += accuracy(logits, y) * batch_size
        total_samples += batch_size

    avg_loss = total_loss / total_samples
    avg_acc  = total_acc / total_samples
    return avg_loss, avg_acc


def train_one_epoch_tagger(model, dataloader, loss_fn, optimizer, device="cpu"):
    """
    序列标注：(B,T,D) -> (B,T,num_tags)
    """
    model.train()
    total_loss, total_acc, total_tokens = 0.0, 0.0, 0

    for X, y in dataloader:
        X, y = X.to(device), y.to(device)

        zero_grad(model)
        logits, _ = model(X)  # (B,T,C)
        loss = loss_fn(logits, y)
        loss.backward()
        step_optimizer(optimizer, model)

        B, T = y.shape
        total_loss += loss.item() * B * T
        acc = token_accuracy(logits, y)
        total_acc  += acc * B * T
        total_tokens += B * T

    avg_loss = total_loss / total_tokens
    avg_acc  = total_acc  / total_tokens
    return avg_loss, avg_acc


@torch.no_grad()
def evaluate_tagger(model, dataloader, loss_fn, device="cpu"):
    model.eval()
    total_loss, total_acc, total_tokens = 0.0, 0.0, 0

    for X, y in dataloader:
        X, y = X.to(device), y.to(device)

        logits, _ = model(X)
        loss = loss_fn(logits, y)

        B, T = y.shape
        total_loss += loss.item() * B * T
        acc = token_accuracy(logits, y)
        total_acc  += acc * B * T
        total_tokens += B * T

    avg_loss = total_loss / total_tokens
    avg_acc  = total_acc  / total_tokens
    return avg_loss, avg_acc


def train_one_epoch_lm(model, dataloader, loss_fn, optimizer, device="cpu"):
    """
    语言模型：
    - dataloader 返回 (input_ids, target_ids)，形状 (B,T)
    - model: RNNLanguageModel
    """
    model.train()
    total_loss, total_tokens = 0.0, 0

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)

        zero_grad(model)
        logits, _ = model(x)         # (B,T,V)
        loss = loss_fn(logits, y)
        loss.backward()
        step_optimizer(optimizer, model)

        B, T = y.shape
        total_loss += loss.item() * B * T
        total_tokens += B * T

    avg_loss = total_loss / total_tokens
    return avg_loss


@torch.no_grad()
def evaluate_lm(model, dataloader, loss_fn, device="cpu"):
    model.eval()
    total_loss, total_tokens = 0.0, 0

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)

        logits, _ = model(x)
        loss = loss_fn(logits, y)

        B, T = y.shape
        total_loss += loss.item() * B * T
        total_tokens += B * T

    avg_loss = total_loss / total_tokens
    return avg_loss
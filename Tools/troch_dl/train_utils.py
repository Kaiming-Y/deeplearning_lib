import torch
from .base import get_device

def train_one_epoch(model, dataloader, loss_fn, optimizer, device=None):
    """
    model: nn.Module
    dataloader: 迭代返回 (inputs, targets)
    loss_fn: function(outputs, targets) -> loss tensor
    optimizer: torch.optim.Optimizer
    """
    if device is None:
        device = get_device()
    model.train()
    total_loss = 0.0
    total_examples = 0

    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_fn(outputs, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size

    return total_loss / max(1, total_examples)


def evaluate(model, dataloader, loss_fn=None, device=None):
    if device is None:
        device = get_device()
    model.eval()
    total_loss = 0.0
    total_examples = 0
    all_outputs = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            all_outputs.append(outputs.cpu())
            all_targets.append(targets.cpu())

            if loss_fn is not None:
                loss = loss_fn(outputs, targets)
                batch_size = targets.size(0)
                total_loss += loss.item() * batch_size
                total_examples += batch_size

    outputs = torch.cat(all_outputs, dim=0)
    targets = torch.cat(all_targets, dim=0)

    if loss_fn is not None:
        avg_loss = total_loss / max(1, total_examples)
        return avg_loss, outputs, targets
    else:
        return outputs, targets
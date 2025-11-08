import torch

def accuracy(outputs, targets, topk=(1,)):
    """
    outputs: (N, C) logits or probs
    targets: (N,) long
    返回: [top1, topk...] 的 list
    """
    with torch.no_grad():
        maxk = max(topk)
        _, pred = outputs.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()  # (maxk, N)
        correct = pred.eq(targets.view(1, -1))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0)
            res.append((correct_k / targets.size(0)).item())
        return res if len(res) > 1 else res[0]


def confusion_matrix(outputs, targets, num_classes=None):
    """
    outputs: (N, C) or (N,) predicted labels
    targets: (N,)
    """
    with torch.no_grad():
        if outputs.dim() == 2:
            preds = outputs.argmax(dim=1)
        else:
            preds = outputs
        targets = targets

        if num_classes is None:
            num_classes = max(int(preds.max()), int(targets.max())) + 1

        cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
        for t, p in zip(targets, preds):
            cm[t.long(), p.long()] += 1
        return cm


def precision_recall_f1(outputs, targets, num_classes=None, average="macro", eps=1e-12):
    """
    average: "macro" 或 "none"
    """
    cm = confusion_matrix(outputs, targets, num_classes=num_classes).float()
    tp = torch.diag(cm)
    fp = cm.sum(dim=0) - tp
    fn = cm.sum(dim=1) - tp

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)

    if average == "macro":
        return precision.mean().item(), recall.mean().item(), f1.mean().item()
    return precision, recall, f1
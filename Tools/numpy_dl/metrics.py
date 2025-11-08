import numpy as np

def accuracy(y_pred, y_true):
    """
    y_pred: (N,) int labels or (N, C) scores/probs
    y_true: (N,) int labels
    """
    y_true = np.asarray(y_true)
    if y_pred.ndim == 2:
        y_pred = np.argmax(y_pred, axis=1)
    return np.mean(y_pred == y_true)


def confusion_matrix(y_pred, y_true, num_classes=None):
    y_true = np.asarray(y_true)
    if y_pred.ndim == 2:
        y_pred = np.argmax(y_pred, axis=1)
    if num_classes is None:
        num_classes = max(y_true.max(), y_pred.max()) + 1
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def precision_recall_f1(y_pred, y_true, num_classes=None, average="macro", eps=1e-12):
    """
    average: "macro" or "none"
    """
    cm = confusion_matrix(y_pred, y_true, num_classes)
    tp = np.diag(cm)
    fp = np.sum(cm, axis=0) - tp
    fn = np.sum(cm, axis=1) - tp

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)

    if average == "macro":
        return precision.mean(), recall.mean(), f1.mean()
    return precision, recall, f1
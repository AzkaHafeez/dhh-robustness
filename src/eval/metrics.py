"""Alert-focused metrics."""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, recall_score


def accuracy(y, pred):
    return float(np.mean(np.asarray(y) == np.asarray(pred)))


def macro_f1(y, pred):
    return float(f1_score(y, pred, average="macro", labels=np.unique(y), zero_division=0))


def per_class_recall(y, pred, labels):
    return recall_score(y, pred, labels=labels, average=None, zero_division=0)


def critical_recall(y, pred, critical):
    """Mean per-class recall over the critical classes present in y."""
    present = [c for c in critical if c in set(np.asarray(y).tolist())]
    return float(np.mean(per_class_recall(y, pred, present))) if present else float("nan")


def false_alarm_rate(probs, y, critical, tau=0.5):
    """Share of non-critical clips whose top-1 class is critical with probability >= tau."""
    probs, y = np.asarray(probs), np.asarray(y)
    quiet = ~np.isin(y, critical)
    if not quiet.any():
        return float("nan")
    top = probs[quiet].argmax(axis=1)
    fired = np.isin(top, critical) & (probs[quiet].max(axis=1) >= tau)
    return float(fired.mean())


def confusion(y, pred, n_classes=50):
    return confusion_matrix(y, pred, labels=np.arange(n_classes))


def top_k_recall(probs, y, k=3):
    top = np.argsort(probs, axis=1)[:, -k:]
    return float(np.mean([t in row for t, row in zip(y, top)]))


def summarise(probs, y, critical, tau=0.5):
    pred = np.asarray(probs).argmax(axis=1)
    return {"accuracy": accuracy(y, pred), "macro_f1": macro_f1(y, pred),
            "critical_recall": critical_recall(y, pred, critical),
            "false_alarm_rate": false_alarm_rate(probs, y, critical, tau)}

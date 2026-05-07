import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from .config import LABELS


def compute_metrics_from_arrays(y_true, y_pred) -> dict:
    label_ids = list(range(len(LABELS)))
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", labels=label_ids, zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", labels=label_ids, zero_division=0)
    per_class = f1_score(y_true, y_pred, average=None, labels=label_ids, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)
    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class_f1": {LABELS[i]: float(per_class[i]) for i in range(len(LABELS))},
        "confusion_matrix": cm.tolist(),
    }


def hf_compute_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(labels, preds)),
    }

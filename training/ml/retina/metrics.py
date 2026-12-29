from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support)
from .data import CLASSES

def compute_metrics(y_true, y_pred):
    labels = list(range(5))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "quadratic_weighted_kappa": float(cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic")),
        "per_class": {c: {"precision": float(p[i]), "sensitivity": float(r[i]),
                          "f1": float(f[i]), "support": int(s[i])} for i, c in enumerate(CLASSES)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }

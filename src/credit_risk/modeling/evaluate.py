"""Métricas de classificação binária (classe positiva = 1, inadimplência)."""

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

POSITIVE_CLASS = 1


def _round(value: float) -> float:
    return round(float(value), 4)


def compute_metrics(y_true: Any, y_score: Any, threshold: float) -> dict[str, Any]:
    """Métricas no limiar dado; ROC-AUC e AP ficam `None` se houver uma só classe."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y_true)) == 2
    return {
        "rows": int(len(y_true)),
        "positive_class": POSITIVE_CLASS,
        "threshold": threshold,
        "accuracy": _round(accuracy_score(y_true, y_pred)),
        "precision": _round(precision_score(y_true, y_pred, zero_division=0)),
        "recall": _round(recall_score(y_true, y_pred, zero_division=0)),
        "f1": _round(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": _round(roc_auc_score(y_true, y_score)) if both_classes else None,
        "average_precision": (
            _round(average_precision_score(y_true, y_score)) if both_classes else None
        ),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "observed_default_rate": _round(y_true.mean()),
        "predicted_default_rate": _round(y_pred.mean()),
    }

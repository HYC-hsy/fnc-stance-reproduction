"""Standard classification metrics for FNC-1 evaluation."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.eval.official_scorer import LABELS


def classification_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    """Compute conventional multi-class classification metrics."""

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Label length mismatch. Got {len(y_true)} gold labels and {len(y_pred)} predictions."
        )

    accuracy = accuracy_score(y_true, y_pred)
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        average="weighted",
        zero_division=0,
    )
    per_class_precision, per_class_recall, per_class_f1, per_class_support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=LABELS,
            average=None,
            zero_division=0,
        )
    )

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "per_class": {},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "labels": LABELS.copy(),
    }

    for idx, label in enumerate(LABELS):
        metrics["per_class"][label] = {
            "precision": float(per_class_precision[idx]),
            "recall": float(per_class_recall[idx]),
            "f1": float(per_class_f1[idx]),
            "support": int(per_class_support[idx]),
        }

    return metrics


def confusion_matrix_df(y_true: list[str], y_pred: list[str]) -> pd.DataFrame:
    """Return the confusion matrix as a labeled DataFrame."""

    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    return pd.DataFrame(matrix, index=LABELS, columns=LABELS)

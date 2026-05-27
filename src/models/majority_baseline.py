"""Majority baseline for FNC-1 Stage 1."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pandas as pd

from src.eval.metrics import classification_metrics, confusion_matrix_df
from src.eval.official_scorer import fnc_score

MAJORITY_LABEL = "unrelated"
BASELINE_RESULTS_COLUMNS = [
    "model",
    "split",
    "official_score",
    "max_score",
    "relative_score",
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "agree_f1",
    "disagree_f1",
    "discuss_f1",
    "unrelated_f1",
    "notes",
]


def predict_majority(dev_df: pd.DataFrame) -> list[str]:
    """Predict the majority class for all rows."""

    return [MAJORITY_LABEL] * len(dev_df)


def evaluate_majority_baseline(dev_df: pd.DataFrame, y_pred: list[str]) -> dict[str, Any]:
    """Evaluate majority predictions with official and standard metrics."""

    y_true = dev_df["Stance"].tolist()
    score_result = fnc_score(y_true, y_pred)
    metrics_result = classification_metrics(y_true, y_pred)

    return {
        "score": score_result,
        "metrics": metrics_result,
        "confusion_matrix_df": confusion_matrix_df(y_true, y_pred),
    }


def make_baseline_results_row(
    *,
    split_name: str,
    model_name: str,
    evaluation: dict[str, Any],
    notes: str,
) -> dict[str, Any]:
    """Build a normalized row for results/baseline_results.csv."""

    per_class = evaluation["metrics"]["per_class"]
    return {
        "model": model_name,
        "split": split_name,
        "official_score": _format_float(evaluation["score"]["official_score"]),
        "max_score": _format_float(evaluation["score"]["max_score"]),
        "relative_score": _format_float(evaluation["score"]["relative_score"]),
        "accuracy": _format_float(evaluation["metrics"]["accuracy"]),
        "macro_f1": _format_float(evaluation["metrics"]["macro_f1"]),
        "weighted_f1": _format_float(evaluation["metrics"]["weighted_f1"]),
        "agree_f1": _format_float(per_class["agree"]["f1"]),
        "disagree_f1": _format_float(per_class["disagree"]["f1"]),
        "discuss_f1": _format_float(per_class["discuss"]["f1"]),
        "unrelated_f1": _format_float(per_class["unrelated"]["f1"]),
        "notes": notes,
    }


def save_confusion_matrix_csv(confusion_df: pd.DataFrame, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    confusion_df.to_csv(out_path, index=True)


def append_baseline_results(row: dict[str, Any], out_path: str | Path) -> None:
    """Append or create the baseline results table."""

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_path.exists()

    with out_path.open("a", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=BASELINE_RESULTS_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({column: row[column] for column in BASELINE_RESULTS_COLUMNS})


def remove_existing_model_rows(
    out_path: str | Path,
    *,
    model_name: str,
    split_name: str,
) -> None:
    """Keep reruns idempotent by removing an existing row for the same model/split."""

    out_path = Path(out_path)
    if not out_path.exists():
        return

    df = pd.read_csv(out_path)
    filtered_df = df[~((df["model"] == model_name) & (df["split"] == split_name))].copy()
    filtered_df.to_csv(out_path, index=False)


def _format_float(value: float) -> str:
    return f"{value:.4f}"

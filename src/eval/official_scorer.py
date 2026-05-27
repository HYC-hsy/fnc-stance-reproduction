"""Official-score-compatible helpers for FNC-1 evaluation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pandas as pd

LABELS = ["agree", "disagree", "discuss", "unrelated"]
RELATED_LABELS = LABELS[:3]
FIELDNAMES = ["Headline", "Body ID", "Stance"]


class FNCScorerError(Exception):
    """Raised when an FNC-1 scoring input is invalid."""


def fnc_score(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    """Compute the official FNC-1 score and confusion matrix."""

    _validate_label_sequences(y_true, y_pred)

    score = 0.0
    confusion_matrix = [[0, 0, 0, 0] for _ in LABELS]

    for gold_label, pred_label in zip(y_true, y_pred):
        if gold_label == pred_label:
            score += 0.25
            if gold_label != "unrelated":
                score += 0.50
        if gold_label in RELATED_LABELS and pred_label in RELATED_LABELS:
            score += 0.25

        confusion_matrix[LABELS.index(gold_label)][LABELS.index(pred_label)] += 1

    null_score, max_score = score_defaults(y_true)
    relative_score = (score / max_score * 100.0) if max_score else 0.0

    return {
        "official_score": float(score),
        "null_score": float(null_score),
        "max_score": float(max_score),
        "relative_score": float(relative_score),
        "confusion_matrix": confusion_matrix,
        "labels": LABELS.copy(),
    }


def score_defaults(y_true: list[str]) -> tuple[float, float]:
    """Return the all-unrelated baseline score and the maximum possible score."""

    _validate_single_label_sequence(y_true)
    unrelated_count = sum(label == "unrelated" for label in y_true)
    null_score = 0.25 * unrelated_count
    max_score = null_score + (len(y_true) - unrelated_count)
    return float(null_score), float(max_score)


def save_prediction_csv(df: pd.DataFrame, y_pred: list[str], out_path: str | Path) -> None:
    """Save predictions in the official CSV submission format."""

    required_columns = ["Headline", "Body ID"]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for prediction export: {missing}")

    if len(df) != len(y_pred):
        raise ValueError(
            f"Prediction length mismatch. Got {len(df)} rows and {len(y_pred)} predictions."
        )

    _validate_single_label_sequence(y_pred)

    out_df = df.loc[:, required_columns].copy()
    out_df["Stance"] = y_pred

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)


def load_submission_csv(path: str | Path) -> list[dict[str, str]]:
    """Load an official-format submission CSV."""

    try:
        with Path(path).open("r", encoding="utf-8", newline="") as file_obj:
            reader = csv.DictReader(file_obj)
            if reader.fieldnames != FIELDNAMES:
                raise FNCScorerError(
                    f"Incorrect headers in {path}. Expected {FIELDNAMES}, got {reader.fieldnames}."
                )
            rows = list(reader)
    except FileNotFoundError as exc:
        raise FNCScorerError(f"Could not find file: {path}") from exc

    if not rows:
        raise FNCScorerError(f"No data found in submission file: {path}")

    return rows


def score_submission_files(gold_path: str | Path, pred_path: str | Path) -> dict[str, Any]:
    """Score two official-format CSV files against each other."""

    gold_rows = load_submission_csv(gold_path)
    pred_rows = load_submission_csv(pred_path)
    if len(gold_rows) != len(pred_rows):
        raise FNCScorerError(
            f"Submission length mismatch. Gold has {len(gold_rows)} rows, "
            f"predictions have {len(pred_rows)} rows."
        )

    y_true: list[str] = []
    y_pred: list[str] = []

    for line_number, (gold_row, pred_row) in enumerate(zip(gold_rows, pred_rows), start=2):
        if (
            gold_row["Headline"] != pred_row["Headline"]
            or gold_row["Body ID"] != pred_row["Body ID"]
        ):
            raise FNCScorerError(
                "Entry mismatch at line "
                f"{line_number}: expected ({gold_row['Headline']!r}, {gold_row['Body ID']!r}) "
                f"got ({pred_row['Headline']!r}, {pred_row['Body ID']!r})."
            )
        y_true.append(gold_row["Stance"])
        y_pred.append(pred_row["Stance"])

    return fnc_score(y_true, y_pred)


def _validate_label_sequences(y_true: list[str], y_pred: list[str]) -> None:
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Label length mismatch. Got {len(y_true)} gold labels and {len(y_pred)} predictions."
        )
    _validate_single_label_sequence(y_true)
    _validate_single_label_sequence(y_pred)


def _validate_single_label_sequence(labels: list[str]) -> None:
    invalid = sorted(set(labels) - set(LABELS))
    if invalid:
        raise ValueError(f"Found invalid FNC labels: {invalid}")

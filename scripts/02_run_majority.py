#!/usr/bin/env python
"""Run the all-unrelated majority baseline on the dev split."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.eval.official_scorer import save_prediction_csv
from src.models.majority_baseline import (
    append_baseline_results,
    evaluate_majority_baseline,
    make_baseline_results_row,
    predict_majority,
    remove_existing_model_rows,
    save_confusion_matrix_csv,
)

MODEL_NAME = "Majority: all unrelated"
SPLIT_NAME = "dev"


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    dev_split_path = project_root / "data" / "processed" / "dev_split.csv"
    prediction_path = project_root / "results" / "predictions" / "dev_majority.csv"
    confusion_path = (
        project_root / "results" / "confusion_matrices" / "majority_confusion_matrix.csv"
    )
    baseline_results_path = project_root / "results" / "baseline_results.csv"

    dev_df = pd.read_csv(dev_split_path)
    y_pred = predict_majority(dev_df)
    evaluation = evaluate_majority_baseline(dev_df, y_pred)

    save_prediction_csv(dev_df, y_pred, prediction_path)
    save_confusion_matrix_csv(evaluation["confusion_matrix_df"], confusion_path)

    remove_existing_model_rows(
        baseline_results_path,
        model_name=MODEL_NAME,
        split_name=SPLIT_NAME,
    )
    row = make_baseline_results_row(
        split_name=SPLIT_NAME,
        model_name=MODEL_NAME,
        evaluation=evaluation,
        notes="All dev examples are predicted as unrelated.",
    )
    append_baseline_results(row, baseline_results_path)

    print(f"Saved predictions to {prediction_path}")
    print(f"Saved confusion matrix to {confusion_path}")
    print(f"Updated baseline results at {baseline_results_path}")
    print(f"Official score: {row['official_score']}")
    print(f"Relative score: {row['relative_score']}")
    print(f"Accuracy: {row['accuracy']}")
    print(f"Macro-F1: {row['macro_f1']}")


if __name__ == "__main__":
    main()

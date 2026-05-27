#!/usr/bin/env python
"""Run selected Stage 1 models on the official FNC-1 competition test set."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.load_fnc import (
    FNCPaths,
    build_pairs,
    load_train_bodies,
    load_train_stances,
)
from src.eval.metrics import classification_metrics
from src.eval.official_scorer import (
    load_submission_csv,
    save_prediction_csv,
    score_submission_files,
)
from src.features.tfidf_features import TfidfFeatureConfig
from src.models.majority_baseline import BASELINE_RESULTS_COLUMNS
from src.models.tfidf_linear_svm import LinearSVMConfig, train_and_evaluate_linear_svm
from src.models.tfidf_logreg import LogisticRegressionConfig, train_and_evaluate_logreg


RESULT_COLUMNS = BASELINE_RESULTS_COLUMNS


def load_official_train_and_competition_test(project_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = FNCPaths.from_project_root(project_root)
    train_pairs_df = pd.read_csv(project_root / "data" / "processed" / "train_pairs.csv")

    competition_stances_df = load_train_stances(paths.competition_test_stances_path)
    competition_bodies_df = load_train_bodies(paths.competition_test_bodies_path)
    competition_pairs_df = build_pairs(competition_stances_df, competition_bodies_df)

    return train_pairs_df, competition_pairs_df


def append_or_replace_result(row: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    if out_path.exists():
        with out_path.open("r", encoding="utf-8", newline="") as file_obj:
            reader = csv.DictReader(file_obj)
            rows = list(reader)

    rows = [
        existing
        for existing in rows
        if not (
            existing["model"] == row["model"]
            and existing["split"] == row["split"]
        )
    ]
    rows.append(row)

    with out_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def make_result_row(
    *,
    model_name: str,
    score_result: dict[str, Any],
    metrics_result: dict[str, Any],
    notes: str,
) -> dict[str, Any]:
    per_class = metrics_result["per_class"]
    return {
        "model": model_name,
        "split": "competition_test",
        "official_score": f"{score_result['official_score']:.4f}",
        "max_score": f"{score_result['max_score']:.4f}",
        "relative_score": f"{score_result['relative_score']:.4f}",
        "accuracy": f"{metrics_result['accuracy']:.4f}",
        "macro_f1": f"{metrics_result['macro_f1']:.4f}",
        "weighted_f1": f"{metrics_result['weighted_f1']:.4f}",
        "agree_f1": f"{per_class['agree']['f1']:.4f}",
        "disagree_f1": f"{per_class['disagree']['f1']:.4f}",
        "discuss_f1": f"{per_class['discuss']['f1']:.4f}",
        "unrelated_f1": f"{per_class['unrelated']['f1']:.4f}",
        "notes": notes,
    }


def save_json_summary(payload: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def evaluate_prediction_file(
    *,
    gold_path: Path,
    pred_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    score_result = score_submission_files(gold_path, pred_path)
    gold_rows = load_submission_csv(gold_path)
    pred_rows = load_submission_csv(pred_path)
    y_true = [row["Stance"] for row in gold_rows]
    y_pred = [row["Stance"] for row in pred_rows]
    metrics_result = classification_metrics(y_true, y_pred)
    return score_result, metrics_result


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    paths = FNCPaths.from_project_root(project_root)
    train_pairs_df, competition_pairs_df = load_official_train_and_competition_test(project_root)

    results_csv_path = project_root / "results" / "competition_test_results.csv"

    runs = [
        {
            "model_name": "Majority: all unrelated",
            "suffix": "competition_majority",
            "notes": "All competition test examples are predicted as unrelated.",
            "kind": "majority",
        },
        {
            "model_name": "TF-IDF + Logistic Regression",
            "suffix": "competition_tfidf_logreg",
            "notes": "Official train -> competition test; class_weight=None.",
            "kind": "logreg",
            "feature_config": TfidfFeatureConfig(),
            "model_config": LogisticRegressionConfig(class_weight=None, C=2.0),
        },
        {
            "model_name": "TF-IDF + Logistic Regression (tuned)",
            "suffix": "competition_tfidf_logreg_tuned",
            "notes": (
                "Official train -> competition test; "
                "stop_words=None, min_df=1, max_features=100000, class_weight=None."
            ),
            "kind": "logreg",
            "feature_config": TfidfFeatureConfig(
                stop_words=None,
                min_df=1,
                max_features=100000,
            ),
            "model_config": LogisticRegressionConfig(class_weight=None, C=4.0),
        },
        {
            "model_name": "TF-IDF + Linear SVM + class weight",
            "suffix": "competition_tfidf_svm_balanced",
            "notes": "Official train -> competition test; LinearSVC; class_weight=balanced.",
            "kind": "svm",
            "feature_config": TfidfFeatureConfig(),
            "model_config": LinearSVMConfig(class_weight="balanced", C=1.0),
        },
    ]

    for run in runs:
        prediction_path = project_root / "results" / "predictions" / f"{run['suffix']}.csv"
        log_path = project_root / "results" / "logs" / f"{run['suffix']}.json"

        if run["kind"] == "majority":
            y_pred = ["unrelated"] * len(competition_pairs_df)
            save_prediction_csv(competition_pairs_df, y_pred, prediction_path)
            fit_summary = {
                "model_kind": "majority",
                "num_predictions": len(y_pred),
            }
        elif run["kind"] == "logreg":
            result = train_and_evaluate_logreg(
                train_pairs_df,
                competition_pairs_df,
                feature_config=run["feature_config"],
                model_config=run["model_config"],
            )
            save_prediction_csv(competition_pairs_df, result["y_pred"], prediction_path)
            fit_summary = {
                "model_kind": "logreg",
                "feature_dim": result["feature_dim"],
                "train_time_seconds": result["train_time_seconds"],
                "predict_time_seconds": result["predict_time_seconds"],
                "feature_config": result["feature_config"],
                "model_config": result["model_config"],
            }
        else:
            result = train_and_evaluate_linear_svm(
                train_pairs_df,
                competition_pairs_df,
                feature_config=run["feature_config"],
                model_config=run["model_config"],
            )
            save_prediction_csv(competition_pairs_df, result["y_pred"], prediction_path)
            fit_summary = {
                "model_kind": "svm",
                "feature_dim": result["feature_dim"],
                "train_time_seconds": result["train_time_seconds"],
                "predict_time_seconds": result["predict_time_seconds"],
                "feature_config": result["feature_config"],
                "model_config": result["model_config"],
            }

        score_result, metrics_result = evaluate_prediction_file(
            gold_path=paths.competition_test_stances_path,
            pred_path=prediction_path,
        )
        row = make_result_row(
            model_name=run["model_name"],
            score_result=score_result,
            metrics_result=metrics_result,
            notes=run["notes"],
        )
        append_or_replace_result(row, results_csv_path)
        save_json_summary(
            {
                "result_row": row,
                "score": score_result,
                "metrics": metrics_result,
                "fit_summary": fit_summary,
            },
            log_path,
        )

        print(run["model_name"])
        print(f"  Official score: {row['official_score']}")
        print(f"  Relative score: {row['relative_score']}")
        print(f"  Accuracy: {row['accuracy']}")
        print(f"  Macro-F1: {row['macro_f1']}")


if __name__ == "__main__":
    main()

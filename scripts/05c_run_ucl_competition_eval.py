#!/usr/bin/env python
"""Run the UCL-style MLP reproduction on the official competition test set."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.load_fnc import FNCPaths
from src.eval.metrics import classification_metrics
from src.eval.official_scorer import load_submission_csv, save_prediction_csv, score_submission_files
from src.features.ucl_features import UCLFeatureConfig, build_ucl_feature_matrices
from src.models.majority_baseline import BASELINE_RESULTS_COLUMNS
from src.models.ucl_mlp import UCLMLPConfig, train_ucl_mlp


RESULT_COLUMNS = BASELINE_RESULTS_COLUMNS
DEFAULT_MODEL_NAME = "UCL-style MLP reproduction"
DEFAULT_MODEL_SUFFIX = "competition_ucl_mlp"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run UCL-style MLP on official train and evaluate on competition test."
    )
    parser.add_argument(
        "--use-test-in-tfidf-vocab",
        action="store_true",
        help=(
            "Fit the TF-IDF vocabulary on official train + competition test texts. "
            "Use only for code-aligned probing, not as the default formal setting."
        ),
    )
    parser.add_argument(
        "--disable-output-layer-dropout",
        action="store_true",
        help="Disable the second dropout applied before logits.",
    )
    parser.add_argument(
        "--l2-mode",
        choices=["standard", "ucl_broadcast"],
        default="standard",
        help="Choose between standard L2 and a code-aligned broadcast-style L2 term.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for the modernized PyTorch reproduction.",
    )
    return parser.parse_args()


def load_official_train_and_competition_test(project_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_pairs_df = pd.read_csv(project_root / "data" / "processed" / "train_pairs.csv")
    competition_pairs_df = pd.read_csv(project_root / "data" / "processed" / "competition_test_pairs.csv")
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
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    paths = FNCPaths.from_project_root(project_root)
    train_pairs_df, competition_pairs_df = load_official_train_and_competition_test(project_root)

    feature_config = UCLFeatureConfig(use_test_in_tfidf_vocab=args.use_test_in_tfidf_vocab)
    feature_result = build_ucl_feature_matrices(
        train_pairs_df,
        competition_pairs_df,
        config=feature_config,
    )

    model_config = UCLMLPConfig(
        input_dim=feature_result["feature_dim"],
        output_layer_dropout=not args.disable_output_layer_dropout,
        l2_mode=args.l2_mode,
        seed=args.seed,
    )
    result = train_ucl_mlp(
        feature_result["X_train"],
        feature_result["y_train"],
        feature_result["X_eval"],
        model_config,
    )
    result["feature_config"] = asdict(feature_config)

    suffix_parts = [DEFAULT_MODEL_SUFFIX]
    name_parts = [DEFAULT_MODEL_NAME]
    if args.use_test_in_tfidf_vocab:
        suffix_parts.append("code_aligned")
        name_parts.append("(code-aligned TF-IDF vocab)")
    if args.disable_output_layer_dropout:
        suffix_parts.append("no_output_dropout")
        name_parts.append("(no output dropout)")
    if args.l2_mode != "standard":
        suffix_parts.append(args.l2_mode)
        name_parts.append(f"({args.l2_mode})")
    if args.seed != 42:
        suffix_parts.append(f"seed{args.seed}")
        name_parts.append(f"(seed={args.seed})")

    model_suffix = "_".join(suffix_parts)
    model_name = " ".join(name_parts)
    prediction_path = project_root / "results" / "predictions" / f"{model_suffix}.csv"
    log_path = project_root / "results" / "logs" / f"{model_suffix}.json"
    results_csv_path = project_root / "results" / "competition_test_results.csv"

    save_prediction_csv(competition_pairs_df, result["y_pred"], prediction_path)

    score_result, metrics_result = evaluate_prediction_file(
        gold_path=paths.competition_test_stances_path,
        pred_path=prediction_path,
    )

    notes = (
        "Official train -> competition test; "
        f"UCL-style features + one-hidden-layer MLP; "
        f"use_test_in_tfidf_vocab={args.use_test_in_tfidf_vocab}; "
        f"output_layer_dropout={not args.disable_output_layer_dropout}; "
        f"l2_mode={args.l2_mode}; seed={args.seed}."
    )
    row = make_result_row(
        model_name=model_name,
        score_result=score_result,
        metrics_result=metrics_result,
        notes=notes,
    )
    append_or_replace_result(row, results_csv_path)

    payload = {
        "result_row": row,
        "score": score_result,
        "metrics": metrics_result,
        "fit_summary": {
            "feature_dim": result["feature_dim"],
            "train_time_seconds": result["train_time_seconds"],
            "predict_time_seconds": result["predict_time_seconds"],
            "feature_config": result["feature_config"],
            "model_config": result["model_config"],
            "device": result["device"],
            "train_loss_history": result["train_loss_history"],
        },
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(model_name)
    print(f"  Official score: {score_result['official_score']:.4f}")
    print(f"  Relative score: {score_result['relative_score']:.4f}")
    print(f"  Accuracy: {metrics_result['accuracy']:.4f}")
    print(f"  Macro-F1: {metrics_result['macro_f1']:.4f}")
    print(f"  Feature dim: {result['feature_dim']}")
    print(f"  Train time (s): {result['train_time_seconds']:.4f}")
    print(f"  Predict time (s): {result['predict_time_seconds']:.4f}")
    print(f"  use_test_in_tfidf_vocab: {args.use_test_in_tfidf_vocab}")
    print(f"  output_layer_dropout: {not args.disable_output_layer_dropout}")
    print(f"  l2_mode: {args.l2_mode}")
    print(f"  seed: {args.seed}")
    print(f"  Saved predictions to: {prediction_path}")
    print(f"  Saved log to: {log_path}")


if __name__ == "__main__":
    main()

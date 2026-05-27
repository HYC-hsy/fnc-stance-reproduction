#!/usr/bin/env python
"""Run the UCL-style MLP reproduction on the leakage-free dev split."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.features.ucl_features import UCLFeatureConfig, build_ucl_feature_matrices
from src.models.ucl_mlp import UCLMLPConfig, persist_ucl_mlp_run, train_ucl_mlp


MODEL_NAME = "UCL-style MLP reproduction"
MODEL_SUFFIX = "ucl_mlp"


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    train_df = pd.read_csv(project_root / "data" / "processed" / "train_split.csv")
    dev_df = pd.read_csv(project_root / "data" / "processed" / "dev_split.csv")

    feature_config = UCLFeatureConfig()
    feature_result = build_ucl_feature_matrices(train_df, dev_df, config=feature_config)

    model_config = UCLMLPConfig(input_dim=feature_result["feature_dim"])
    result = train_ucl_mlp(
        feature_result["X_train"],
        feature_result["y_train"],
        feature_result["X_eval"],
        model_config,
        y_eval=feature_result["y_eval"],
    )
    result["feature_config"] = asdict(feature_config)

    prediction_path = project_root / "results" / "predictions" / f"dev_{MODEL_SUFFIX}.csv"
    confusion_path = (
        project_root / "results" / "confusion_matrices" / f"{MODEL_SUFFIX}_confusion_matrix.csv"
    )
    baseline_results_path = project_root / "results" / "baseline_results.csv"
    log_path = project_root / "results" / "logs" / f"{MODEL_SUFFIX}.json"

    notes = (
        "UCL-style features = headline TF + body TF + TF-IDF cosine; "
        "train-only TF-IDF vocab on dev; one-hidden-layer MLP."
    )
    persist_ucl_mlp_run(
        dev_df=dev_df,
        result=result,
        prediction_path=prediction_path,
        confusion_path=confusion_path,
        baseline_results_path=baseline_results_path,
        log_path=log_path,
        model_name=MODEL_NAME,
        notes=notes,
    )

    print(MODEL_NAME)
    print(f"  Official score: {result['score']['official_score']:.4f}")
    print(f"  Relative score: {result['score']['relative_score']:.4f}")
    print(f"  Accuracy: {result['metrics']['accuracy']:.4f}")
    print(f"  Macro-F1: {result['metrics']['macro_f1']:.4f}")
    print(f"  Feature dim: {result['feature_dim']}")
    print(f"  Train time (s): {result['train_time_seconds']:.4f}")
    print(f"  Predict time (s): {result['predict_time_seconds']:.4f}")
    print(f"  Saved predictions to: {prediction_path}")
    print(f"  Saved confusion matrix to: {confusion_path}")
    print(f"  Saved log to: {log_path}")


if __name__ == "__main__":
    main()

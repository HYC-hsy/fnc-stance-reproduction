#!/usr/bin/env python
"""Run the TF-IDF + Logistic Regression baselines on the dev split."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.features.tfidf_features import TfidfFeatureConfig
from src.models.tfidf_logreg import (
    LogisticRegressionConfig,
    persist_logreg_run,
    train_and_evaluate_logreg,
)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    train_df = pd.read_csv(project_root / "data" / "processed" / "train_split.csv")
    dev_df = pd.read_csv(project_root / "data" / "processed" / "dev_split.csv")

    feature_config = TfidfFeatureConfig()
    runs = [
        {
            "model_name": "TF-IDF + Logistic Regression",
            "suffix": "tfidf_logreg",
            "notes": "Pair text = Headline + [SEP] + articleBody; class_weight=None.",
            "model_config": LogisticRegressionConfig(class_weight=None, C=2.0),
        },
        {
            "model_name": "TF-IDF + Logistic Regression + class weight",
            "suffix": "tfidf_logreg_balanced",
            "notes": "Pair text = Headline + [SEP] + articleBody; class_weight=balanced.",
            "model_config": LogisticRegressionConfig(class_weight="balanced", C=2.0),
        },
        {
            "model_name": "TF-IDF + Logistic Regression (tuned)",
            "suffix": "tfidf_logreg_tuned",
            "notes": (
                "Pair text = Headline + [SEP] + articleBody; "
                "stop_words=None, min_df=1, max_features=100000, class_weight=None."
            ),
            "feature_config": TfidfFeatureConfig(
                stop_words=None,
                min_df=1,
                max_features=100000,
            ),
            "model_config": LogisticRegressionConfig(class_weight=None, C=4.0),
        },
    ]

    baseline_results_path = project_root / "results" / "baseline_results.csv"

    for run in runs:
        result = train_and_evaluate_logreg(
            train_df,
            dev_df,
            feature_config=run.get("feature_config", feature_config),
            model_config=run["model_config"],
        )
        persist_logreg_run(
            dev_df=dev_df,
            result=result,
            prediction_path=project_root / "results" / "predictions" / f"dev_{run['suffix']}.csv",
            confusion_path=(
                project_root
                / "results"
                / "confusion_matrices"
                / f"{run['suffix']}_confusion_matrix.csv"
            ),
            baseline_results_path=baseline_results_path,
            log_path=project_root / "results" / "logs" / f"{run['suffix']}.json",
            model_name=run["model_name"],
            notes=run["notes"],
        )
        print(run["model_name"])
        print(f"  Official score: {result['score']['official_score']:.4f}")
        print(f"  Relative score: {result['score']['relative_score']:.4f}")
        print(f"  Accuracy: {result['metrics']['accuracy']:.4f}")
        print(f"  Macro-F1: {result['metrics']['macro_f1']:.4f}")
        print(f"  Feature dim: {result['feature_dim']}")
        print(f"  Train time (s): {result['train_time_seconds']:.4f}")
        print(f"  Predict time (s): {result['predict_time_seconds']:.4f}")


if __name__ == "__main__":
    main()

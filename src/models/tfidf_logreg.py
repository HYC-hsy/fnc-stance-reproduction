"""TF-IDF + Logistic Regression baseline for FNC-1."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.eval.metrics import classification_metrics, confusion_matrix_df
from src.eval.official_scorer import fnc_score
from src.features.tfidf_features import (
    TfidfFeatureConfig,
    build_pair_text,
    make_tfidf_vectorizer,
)
from src.models.majority_baseline import (
    append_baseline_results,
    make_baseline_results_row,
    remove_existing_model_rows,
    save_confusion_matrix_csv,
)

DEFAULT_RANDOM_SEED = 42


@dataclass(frozen=True)
class LogisticRegressionConfig:
    max_iter: int = 2000
    random_state: int = DEFAULT_RANDOM_SEED
    class_weight: str | None = None
    C: float = 1.0
    solver: str = "lbfgs"

    def to_model_kwargs(self) -> dict[str, Any]:
        return asdict(self)


def make_logistic_regression_model(
    config: LogisticRegressionConfig | None = None,
) -> LogisticRegression:
    config = config or LogisticRegressionConfig()
    return LogisticRegression(**config.to_model_kwargs())


def train_and_evaluate_logreg(
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    *,
    feature_config: TfidfFeatureConfig | None = None,
    model_config: LogisticRegressionConfig | None = None,
) -> dict[str, Any]:
    """Train the TF-IDF + Logistic Regression baseline and evaluate it on dev."""

    feature_config = feature_config or TfidfFeatureConfig()
    model_config = model_config or LogisticRegressionConfig()

    train_text = build_pair_text(train_df)
    dev_text = build_pair_text(dev_df)
    y_train = train_df["Stance"].tolist()
    y_dev = dev_df["Stance"].tolist()

    vectorizer = make_tfidf_vectorizer(feature_config)
    x_train = vectorizer.fit_transform(train_text)
    x_dev = vectorizer.transform(dev_text)

    model = make_logistic_regression_model(model_config)

    train_start = time.perf_counter()
    model.fit(x_train, y_train)
    train_time_seconds = time.perf_counter() - train_start

    predict_start = time.perf_counter()
    y_pred = model.predict(x_dev).tolist()
    predict_time_seconds = time.perf_counter() - predict_start

    score_result = fnc_score(y_dev, y_pred)
    metrics_result = classification_metrics(y_dev, y_pred)
    confusion_df = confusion_matrix_df(y_dev, y_pred)

    return {
        "y_pred": y_pred,
        "score": score_result,
        "metrics": metrics_result,
        "confusion_matrix_df": confusion_df,
        "feature_dim": int(x_train.shape[1]),
        "train_time_seconds": float(train_time_seconds),
        "predict_time_seconds": float(predict_time_seconds),
        "feature_config": asdict(feature_config),
        "model_config": asdict(model_config),
    }


def save_logreg_log(result: dict[str, Any], out_path: str | Path) -> None:
    """Persist a compact training log for later reporting."""

    per_class = result["metrics"]["per_class"]
    payload = {
        "feature_dim": result["feature_dim"],
        "train_time_seconds": result["train_time_seconds"],
        "predict_time_seconds": result["predict_time_seconds"],
        "feature_config": result["feature_config"],
        "model_config": result["model_config"],
        "official_score": result["score"]["official_score"],
        "max_score": result["score"]["max_score"],
        "relative_score": result["score"]["relative_score"],
        "accuracy": result["metrics"]["accuracy"],
        "macro_f1": result["metrics"]["macro_f1"],
        "weighted_f1": result["metrics"]["weighted_f1"],
        "per_class_f1": {
            label: per_class[label]["f1"]
            for label in ["agree", "disagree", "discuss", "unrelated"]
        },
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def persist_logreg_run(
    *,
    dev_df: pd.DataFrame,
    result: dict[str, Any],
    prediction_path: str | Path,
    confusion_path: str | Path,
    baseline_results_path: str | Path,
    log_path: str | Path,
    model_name: str,
    notes: str,
) -> None:
    """Save all formal artifacts for a logistic-regression run."""

    from src.eval.official_scorer import save_prediction_csv

    save_prediction_csv(dev_df, result["y_pred"], prediction_path)
    save_confusion_matrix_csv(result["confusion_matrix_df"], confusion_path)
    save_logreg_log(result, log_path)

    remove_existing_model_rows(
        baseline_results_path,
        model_name=model_name,
        split_name="dev",
    )
    row = make_baseline_results_row(
        split_name="dev",
        model_name=model_name,
        evaluation=result,
        notes=notes,
    )
    append_baseline_results(row, baseline_results_path)

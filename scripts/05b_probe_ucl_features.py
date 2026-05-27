#!/usr/bin/env python
"""Probe UCL-style features and model choices on the leakage-free dev split."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.eval.metrics import classification_metrics
from src.eval.official_scorer import fnc_score
from src.features.ucl_features import UCLFeatureConfig, build_ucl_feature_matrices
from src.models.ucl_mlp import UCLMLPConfig, train_ucl_mlp


DEFAULT_RANDOM_SEED = 42


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    train_df = pd.read_csv(project_root / "data" / "processed" / "train_split.csv")
    dev_df = pd.read_csv(project_root / "data" / "processed" / "dev_split.csv")

    default_feature_config = UCLFeatureConfig()
    default_features = build_ucl_feature_matrices(train_df, dev_df, config=default_feature_config)

    vocab_probe_feature_config = UCLFeatureConfig(use_test_in_tfidf_vocab=True)
    vocab_probe_features = build_ucl_feature_matrices(train_df, dev_df, config=vocab_probe_feature_config)

    x_train = default_features["X_train"]
    x_dev = default_features["X_eval"]
    y_train = default_features["y_train"]
    y_dev = default_features["y_eval"]

    x_train_no_cos = x_train[:, :-1]
    x_dev_no_cos = x_dev[:, :-1]

    linear_with_cos = train_and_evaluate_linear_probe(x_train, y_train, x_dev, y_dev)
    linear_without_cos = train_and_evaluate_linear_probe(x_train_no_cos, y_train, x_dev_no_cos, y_dev)

    mlp_with_cos = train_ucl_mlp(
        x_train,
        y_train,
        x_dev,
        UCLMLPConfig(input_dim=x_train.shape[1]),
        y_eval=y_dev,
    )
    mlp_without_cos = train_ucl_mlp(
        x_train_no_cos,
        y_train,
        x_dev_no_cos,
        UCLMLPConfig(input_dim=x_train_no_cos.shape[1]),
        y_eval=y_dev,
    )

    train_only_cosines = x_dev[:, -1]
    train_plus_eval_cosines = vocab_probe_features["X_eval"][:, -1]
    cosine_diff = np.abs(train_only_cosines - train_plus_eval_cosines)

    payload = {
        "dataset": {
            "train_rows": int(len(train_df)),
            "dev_rows": int(len(dev_df)),
        },
        "feature_probe": {
            "train_only_vocab": make_feature_summary(default_features),
            "train_plus_eval_vocab": make_feature_summary(vocab_probe_features),
            "dev_cosine_stats_train_only": summarize_array(train_only_cosines),
            "dev_cosine_stats_train_plus_eval": summarize_array(train_plus_eval_cosines),
            "dev_cosine_abs_diff_train_only_vs_train_plus_eval": {
                **summarize_array(cosine_diff),
                "num_changed_over_0_001": int(np.sum(cosine_diff > 0.001)),
                "num_changed_over_0_01": int(np.sum(cosine_diff > 0.01)),
            },
        },
        "model_probe": {
            "linear_with_cosine": summarize_probe_result(linear_with_cos),
            "linear_without_cosine": summarize_probe_result(linear_without_cos),
            "mlp_with_cosine": summarize_probe_result(mlp_with_cos),
            "mlp_without_cosine": summarize_probe_result(mlp_without_cos),
        },
        "derived_comparisons": {
            "linear_cosine_gain": score_delta(linear_with_cos, linear_without_cos),
            "mlp_cosine_gain": score_delta(mlp_with_cos, mlp_without_cos),
            "with_cosine_mlp_vs_linear": score_delta(mlp_with_cos, linear_with_cos),
            "without_cosine_mlp_vs_linear": score_delta(mlp_without_cos, linear_without_cos),
        },
    }

    out_path = project_root / "results" / "logs" / "ucl_feature_probe.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("UCL Feature Probe")
    print("  Feature summaries")
    print(
        "    Train-only vocab feature dim: "
        f"{payload['feature_probe']['train_only_vocab']['feature_dim']}"
    )
    print(
        "    Train+eval vocab feature dim: "
        f"{payload['feature_probe']['train_plus_eval_vocab']['feature_dim']}"
    )
    print(
        "    Dev cosine mean abs diff (train-only vs train+eval vocab): "
        f"{payload['feature_probe']['dev_cosine_abs_diff_train_only_vs_train_plus_eval']['mean']:.6f}"
    )
    print(
        "    Dev cosine changed > 0.01: "
        f"{payload['feature_probe']['dev_cosine_abs_diff_train_only_vs_train_plus_eval']['num_changed_over_0_01']}"
    )

    print("  Model comparisons")
    print_result_line("Linear + cosine", linear_with_cos)
    print_result_line("Linear - cosine", linear_without_cos)
    print_result_line("MLP + cosine", mlp_with_cos)
    print_result_line("MLP - cosine", mlp_without_cos)

    print("  Saved probe log to:", out_path)


def train_and_evaluate_linear_probe(
    x_train: np.ndarray,
    y_train: list[str],
    x_dev: np.ndarray,
    y_dev: list[str],
) -> dict[str, Any]:
    train_start = time.perf_counter()
    model = LogisticRegression(
        max_iter=2000,
        random_state=DEFAULT_RANDOM_SEED,
        solver="lbfgs",
    )
    model.fit(x_train, y_train)
    train_time_seconds = time.perf_counter() - train_start

    predict_start = time.perf_counter()
    y_pred = model.predict(x_dev).tolist()
    predict_time_seconds = time.perf_counter() - predict_start

    return {
        "y_pred": y_pred,
        "score": fnc_score(y_dev, y_pred),
        "metrics": classification_metrics(y_dev, y_pred),
        "feature_dim": int(x_train.shape[1]),
        "train_time_seconds": float(train_time_seconds),
        "predict_time_seconds": float(predict_time_seconds),
    }


def make_feature_summary(feature_result: dict[str, Any]) -> dict[str, Any]:
    fitted = feature_result["fitted_objects"]
    return {
        "feature_dim": int(feature_result["feature_dim"]),
        "tf_vocab_size": int(fitted.tf_vocabulary_size),
        "tfidf_vocab_size": int(fitted.tfidf_vocabulary_size),
        "feature_config": {
            "lim_unigram": fitted.config.lim_unigram,
            "use_test_in_tfidf_vocab": fitted.config.use_test_in_tfidf_vocab,
            "tf_stop_words_mode": fitted.config.tf_stop_words_mode,
            "tfidf_stop_words_mode": fitted.config.tfidf_stop_words_mode,
            "tf_l2_normalize": fitted.config.tf_l2_normalize,
        },
    }


def summarize_probe_result(result: dict[str, Any]) -> dict[str, Any]:
    per_class = result["metrics"]["per_class"]
    return {
        "feature_dim": int(result["feature_dim"]),
        "official_score": float(result["score"]["official_score"]),
        "max_score": float(result["score"]["max_score"]),
        "relative_score": float(result["score"]["relative_score"]),
        "accuracy": float(result["metrics"]["accuracy"]),
        "macro_f1": float(result["metrics"]["macro_f1"]),
        "weighted_f1": float(result["metrics"]["weighted_f1"]),
        "train_time_seconds": float(result["train_time_seconds"]),
        "predict_time_seconds": float(result["predict_time_seconds"]),
        "per_class_f1": {
            label: float(per_class[label]["f1"])
            for label in ["agree", "disagree", "discuss", "unrelated"]
        },
    }


def summarize_array(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "std": float(np.std(values)),
    }


def score_delta(better: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float]:
    return {
        "official_score_delta": float(
            better["score"]["official_score"] - baseline["score"]["official_score"]
        ),
        "relative_score_delta": float(
            better["score"]["relative_score"] - baseline["score"]["relative_score"]
        ),
        "accuracy_delta": float(
            better["metrics"]["accuracy"] - baseline["metrics"]["accuracy"]
        ),
        "macro_f1_delta": float(
            better["metrics"]["macro_f1"] - baseline["metrics"]["macro_f1"]
        ),
    }


def print_result_line(name: str, result: dict[str, Any]) -> None:
    print(
        f"    {name}: "
        f"official={result['score']['official_score']:.2f}, "
        f"relative={result['score']['relative_score']:.4f}, "
        f"accuracy={result['metrics']['accuracy']:.4f}, "
        f"macro_f1={result['metrics']['macro_f1']:.4f}, "
        f"feature_dim={result['feature_dim']}"
    )


if __name__ == "__main__":
    main()

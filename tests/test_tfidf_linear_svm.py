import json
from pathlib import Path

import pandas as pd

from src.features.tfidf_features import TfidfFeatureConfig
from src.models.tfidf_linear_svm import (
    LinearSVMConfig,
    persist_linear_svm_run,
    train_and_evaluate_linear_svm,
)


def _sample_train_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Headline": [
                "claim agree",
                "claim refuted",
                "topic discussion",
                "random other topic",
                "same claim discussed",
                "not related item",
            ],
            "Body ID": [1, 2, 3, 4, 5, 6],
            "articleBody": [
                "body supports claim strongly",
                "body denies claim directly",
                "body discusses issue",
                "completely unrelated article",
                "article discusses claim details",
                "another unrelated report",
            ],
            "Stance": [
                "agree",
                "disagree",
                "discuss",
                "unrelated",
                "discuss",
                "unrelated",
            ],
        }
    )


def _sample_dev_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Headline": ["support claim", "deny claim", "talk issue", "other news"],
            "Body ID": [10, 20, 30, 40],
            "articleBody": [
                "this article supports the claim",
                "this article refutes the claim",
                "this article discusses the issue",
                "this article is unrelated",
            ],
            "Stance": ["agree", "disagree", "discuss", "unrelated"],
        }
    )


def test_train_and_evaluate_linear_svm_returns_metrics_and_predictions() -> None:
    result = train_and_evaluate_linear_svm(
        _sample_train_df(),
        _sample_dev_df(),
        feature_config=TfidfFeatureConfig(min_df=1, max_features=1000),
        model_config=LinearSVMConfig(C=1.0),
    )

    assert len(result["y_pred"]) == len(_sample_dev_df())
    assert result["feature_dim"] > 0
    assert result["score"]["max_score"] > 0
    assert "macro_f1" in result["metrics"]


def test_persist_linear_svm_run_writes_all_artifacts(tmp_path: Path) -> None:
    train_df = _sample_train_df()
    dev_df = _sample_dev_df()
    result = train_and_evaluate_linear_svm(
        train_df,
        dev_df,
        feature_config=TfidfFeatureConfig(min_df=1, max_features=1000),
        model_config=LinearSVMConfig(C=1.0),
    )

    prediction_path = tmp_path / "pred.csv"
    confusion_path = tmp_path / "cm.csv"
    baseline_results_path = tmp_path / "baseline_results.csv"
    log_path = tmp_path / "run_log.json"

    persist_linear_svm_run(
        dev_df=dev_df,
        result=result,
        prediction_path=prediction_path,
        confusion_path=confusion_path,
        baseline_results_path=baseline_results_path,
        log_path=log_path,
        model_name="TF-IDF + Linear SVM",
        notes="test",
    )

    assert prediction_path.exists()
    assert confusion_path.exists()
    assert baseline_results_path.exists()
    assert log_path.exists()

    payload = json.loads(log_path.read_text(encoding="utf-8"))
    assert payload["feature_dim"] > 0
    assert "official_score" in payload

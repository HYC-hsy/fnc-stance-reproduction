import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.ucl_mlp import (
    UCLMLPConfig,
    persist_ucl_mlp_run,
    train_ucl_mlp,
)


def _sample_train_arrays() -> tuple[np.ndarray, list[str]]:
    x_train = np.array(
        [
            [3.0, 0.0, 0.0, 0.0, 0.9],
            [2.8, 0.1, 0.0, 0.0, 0.8],
            [0.0, 3.0, 0.0, 0.0, 0.9],
            [0.1, 2.8, 0.1, 0.0, 0.8],
            [0.0, 0.0, 3.0, 0.0, 0.7],
            [0.0, 0.1, 2.8, 0.1, 0.6],
            [0.0, 0.0, 0.0, 3.0, 0.0],
            [0.1, 0.0, 0.0, 2.8, 0.1],
        ],
        dtype=np.float32,
    )
    y_train = [
        "agree",
        "agree",
        "disagree",
        "disagree",
        "discuss",
        "discuss",
        "unrelated",
        "unrelated",
    ]
    return x_train, y_train


def _sample_eval_arrays() -> tuple[np.ndarray, list[str]]:
    x_eval = np.array(
        [
            [2.9, 0.0, 0.0, 0.0, 0.85],
            [0.0, 2.9, 0.0, 0.0, 0.85],
            [0.0, 0.0, 2.9, 0.0, 0.65],
            [0.0, 0.0, 0.0, 2.9, 0.05],
        ],
        dtype=np.float32,
    )
    y_eval = ["agree", "disagree", "discuss", "unrelated"]
    return x_eval, y_eval


def _sample_dev_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Headline": ["h1", "h2", "h3", "h4"],
            "Body ID": [1, 2, 3, 4],
            "articleBody": ["b1", "b2", "b3", "b4"],
            "Stance": ["agree", "disagree", "discuss", "unrelated"],
        }
    )


def test_train_ucl_mlp_returns_predictions_and_logits() -> None:
    x_train, y_train = _sample_train_arrays()
    x_eval, y_eval = _sample_eval_arrays()

    result = train_ucl_mlp(
        x_train,
        y_train,
        x_eval,
        UCLMLPConfig(input_dim=x_train.shape[1], epochs=20, batch_size=4, hidden_size=16),
        y_eval=y_eval,
    )

    assert len(result["y_pred"]) == len(y_eval)
    assert result["eval_logits"].shape == (len(y_eval), 4)
    assert result["feature_dim"] == x_train.shape[1]
    assert result["score"]["max_score"] > 0
    assert "macro_f1" in result["metrics"]


def test_train_ucl_mlp_is_reproducible_for_same_seed() -> None:
    x_train, y_train = _sample_train_arrays()
    x_eval, y_eval = _sample_eval_arrays()
    config = UCLMLPConfig(
        input_dim=x_train.shape[1],
        epochs=15,
        batch_size=4,
        hidden_size=12,
        seed=123,
    )

    result_a = train_ucl_mlp(x_train, y_train, x_eval, config, y_eval=y_eval)
    result_b = train_ucl_mlp(x_train, y_train, x_eval, config, y_eval=y_eval)

    assert result_a["y_pred"] == result_b["y_pred"]
    assert np.allclose(result_a["eval_logits"], result_b["eval_logits"])


def test_persist_ucl_mlp_run_writes_all_artifacts(tmp_path: Path) -> None:
    x_train, y_train = _sample_train_arrays()
    x_eval, y_eval = _sample_eval_arrays()
    result = train_ucl_mlp(
        x_train,
        y_train,
        x_eval,
        UCLMLPConfig(input_dim=x_train.shape[1], epochs=10, batch_size=4, hidden_size=12),
        y_eval=y_eval,
    )

    prediction_path = tmp_path / "pred.csv"
    confusion_path = tmp_path / "cm.csv"
    baseline_results_path = tmp_path / "baseline_results.csv"
    log_path = tmp_path / "run_log.json"

    persist_ucl_mlp_run(
        dev_df=_sample_dev_df(),
        result=result,
        prediction_path=prediction_path,
        confusion_path=confusion_path,
        baseline_results_path=baseline_results_path,
        log_path=log_path,
        model_name="UCL-style MLP reproduction",
        notes="test",
    )

    assert prediction_path.exists()
    assert confusion_path.exists()
    assert baseline_results_path.exists()
    assert log_path.exists()

    payload = json.loads(log_path.read_text(encoding="utf-8"))
    assert payload["feature_dim"] == x_train.shape[1]
    assert "official_score" in payload


def test_train_ucl_mlp_rejects_input_dim_mismatch() -> None:
    x_train, y_train = _sample_train_arrays()
    x_eval, _ = _sample_eval_arrays()

    try:
        train_ucl_mlp(
            x_train,
            y_train,
            x_eval,
            UCLMLPConfig(input_dim=x_train.shape[1] + 1, epochs=5, batch_size=4),
        )
    except ValueError as exc:
        assert "input_dim" in str(exc)
    else:
        raise AssertionError("Expected ValueError for input_dim mismatch")

from pathlib import Path

import pandas as pd

from src.models.majority_baseline import (
    BASELINE_RESULTS_COLUMNS,
    MAJORITY_LABEL,
    append_baseline_results,
    evaluate_majority_baseline,
    make_baseline_results_row,
    predict_majority,
    remove_existing_model_rows,
)


def _sample_dev_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Headline": ["h1", "h2", "h3", "h4"],
            "Body ID": [1, 2, 3, 4],
            "articleBody": ["b1", "b2", "b3", "b4"],
            "Stance": ["agree", "unrelated", "discuss", "unrelated"],
        }
    )


def test_predict_majority_uses_unrelated_for_every_row() -> None:
    dev_df = _sample_dev_df()
    y_pred = predict_majority(dev_df)

    assert y_pred == [MAJORITY_LABEL] * len(dev_df)


def test_evaluate_majority_baseline_returns_expected_shapes() -> None:
    dev_df = _sample_dev_df()
    y_pred = predict_majority(dev_df)

    evaluation = evaluate_majority_baseline(dev_df, y_pred)

    assert "score" in evaluation
    assert "metrics" in evaluation
    assert evaluation["confusion_matrix_df"].shape == (4, 4)
    assert evaluation["score"]["max_score"] > 0


def test_make_baseline_results_row_has_required_columns() -> None:
    dev_df = _sample_dev_df()
    evaluation = evaluate_majority_baseline(dev_df, predict_majority(dev_df))

    row = make_baseline_results_row(
        split_name="dev",
        model_name="Majority: all unrelated",
        evaluation=evaluation,
        notes="test",
    )

    assert list(row.keys()) == BASELINE_RESULTS_COLUMNS
    assert row["model"] == "Majority: all unrelated"
    assert row["split"] == "dev"


def test_append_and_remove_baseline_results_is_idempotent(tmp_path: Path) -> None:
    dev_df = _sample_dev_df()
    evaluation = evaluate_majority_baseline(dev_df, predict_majority(dev_df))
    row = make_baseline_results_row(
        split_name="dev",
        model_name="Majority: all unrelated",
        evaluation=evaluation,
        notes="test",
    )
    out_path = tmp_path / "baseline_results.csv"

    append_baseline_results(row, out_path)
    append_baseline_results(row, out_path)
    df = pd.read_csv(out_path)
    assert len(df) == 2

    remove_existing_model_rows(out_path, model_name="Majority: all unrelated", split_name="dev")
    df_after = pd.read_csv(out_path)
    assert df_after.empty

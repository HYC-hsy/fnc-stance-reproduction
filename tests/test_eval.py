import csv
from pathlib import Path

import pandas as pd

from src.eval.metrics import classification_metrics, confusion_matrix_df
from src.eval.official_scorer import (
    LABELS,
    fnc_score,
    save_prediction_csv,
    score_defaults,
    score_submission_files,
)


def test_fnc_score_matches_official_scoring_example() -> None:
    y_true = ["agree", "disagree", "discuss", "unrelated"]
    y_pred = ["agree", "discuss", "disagree", "unrelated"]

    result = fnc_score(y_true, y_pred)

    assert result["official_score"] == 1.75
    assert result["max_score"] == 3.25
    assert result["null_score"] == 0.25
    assert result["labels"] == LABELS
    assert result["confusion_matrix"][0][0] == 1
    assert result["confusion_matrix"][1][2] == 1


def test_score_defaults_for_all_unrelated_baseline() -> None:
    y_true = ["agree", "unrelated", "discuss", "unrelated"]
    null_score, max_score = score_defaults(y_true)

    assert null_score == 0.5
    assert max_score == 2.5


def test_classification_metrics_include_fixed_label_order() -> None:
    y_true = ["agree", "disagree", "discuss", "unrelated"]
    y_pred = ["agree", "discuss", "disagree", "unrelated"]

    metrics = classification_metrics(y_true, y_pred)
    cm_df = confusion_matrix_df(y_true, y_pred)

    assert metrics["labels"] == LABELS
    assert set(metrics["per_class"]) == set(LABELS)
    assert metrics["accuracy"] == 0.5
    assert list(cm_df.index) == LABELS
    assert list(cm_df.columns) == LABELS


def test_save_prediction_csv_writes_official_format(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "Headline": ["h1", "h2"],
            "Body ID": [1, 2],
            "articleBody": ["b1", "b2"],
            "Stance": ["agree", "discuss"],
        }
    )
    out_path = tmp_path / "predictions.csv"

    save_prediction_csv(df, ["unrelated", "agree"], out_path)

    with out_path.open("r", encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        rows = list(reader)

    assert reader.fieldnames == ["Headline", "Body ID", "Stance"]
    assert rows[0]["Stance"] == "unrelated"
    assert rows[1]["Body ID"] == "2"


def test_score_submission_files_reads_saved_predictions(tmp_path: Path) -> None:
    gold_path = tmp_path / "gold.csv"
    pred_path = tmp_path / "pred.csv"

    gold_rows = [
        {"Headline": "h1", "Body ID": "1", "Stance": "agree"},
        {"Headline": "h2", "Body ID": "2", "Stance": "unrelated"},
    ]
    pred_rows = [
        {"Headline": "h1", "Body ID": "1", "Stance": "agree"},
        {"Headline": "h2", "Body ID": "2", "Stance": "unrelated"},
    ]

    for path, rows in ((gold_path, gold_rows), (pred_path, pred_rows)):
        with path.open("w", encoding="utf-8", newline="") as file_obj:
            writer = csv.DictWriter(file_obj, fieldnames=["Headline", "Body ID", "Stance"])
            writer.writeheader()
            writer.writerows(rows)

    result = score_submission_files(gold_path, pred_path)
    assert result["official_score"] == result["max_score"] == 1.25


def test_majority_unrelated_predictions_can_be_scored_on_real_dev_split() -> None:
    project_root = Path(__file__).resolve().parents[1]
    dev_df = pd.read_csv(project_root / "data" / "processed" / "dev_split.csv")
    y_true = dev_df["Stance"].tolist()
    y_pred = ["unrelated"] * len(dev_df)

    score_result = fnc_score(y_true, y_pred)
    metrics_result = classification_metrics(y_true, y_pred)

    assert score_result["official_score"] >= 0.0
    assert score_result["max_score"] > 0.0
    assert 0.0 <= metrics_result["accuracy"] <= 1.0

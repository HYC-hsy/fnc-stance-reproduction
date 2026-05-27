from pathlib import Path

import pandas as pd

from src.data.load_fnc import FNCPaths, build_pairs, load_train_bodies, load_train_stances
from src.eval.official_scorer import save_prediction_csv, score_submission_files


def test_build_pairs_supports_competition_test_inputs() -> None:
    project_root = Path(__file__).resolve().parents[1]
    paths = FNCPaths.from_project_root(project_root)

    stances_df = load_train_stances(paths.competition_test_stances_path).head(20)
    bodies_df = load_train_bodies(paths.competition_test_bodies_path)
    pairs_df = build_pairs(stances_df, bodies_df)

    assert list(pairs_df.columns) == ["Headline", "Body ID", "articleBody", "Stance"]
    assert len(pairs_df) == 20


def test_competition_scoring_interface_accepts_saved_predictions(tmp_path: Path) -> None:
    gold_df = pd.DataFrame(
        {
            "Headline": ["h1", "h2", "h3"],
            "Body ID": [1, 2, 3],
            "Stance": ["agree", "unrelated", "discuss"],
        }
    )
    gold_path = tmp_path / "gold.csv"
    pred_path = tmp_path / "competition_preds.csv"
    gold_df.to_csv(gold_path, index=False)
    save_prediction_csv(gold_df, gold_df["Stance"].tolist(), pred_path)

    result = score_submission_files(gold_path, pred_path)

    assert result["official_score"] > 0
    assert result["official_score"] <= result["max_score"]

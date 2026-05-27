import json
from pathlib import Path

import pandas as pd

from src.data.split_by_body import (
    DEFAULT_RANDOM_SEED,
    DEFAULT_TRAIN_RATIO,
    FNCSplitPaths,
    build_split_summary,
    split_pairs_by_body_id,
)


def _sample_pairs_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Headline": ["h1", "h2", "h3", "h4", "h5", "h6"],
            "Body ID": [10, 10, 20, 30, 30, 40],
            "articleBody": ["b10", "b10", "b20", "b30", "b30", "b40"],
            "Stance": ["agree", "discuss", "unrelated", "disagree", "agree", "unrelated"],
        }
    )


def test_split_pairs_by_body_id_prevents_leakage() -> None:
    pairs_df = _sample_pairs_df()

    train_df, dev_df, train_body_ids, dev_body_ids = split_pairs_by_body_id(
        pairs_df,
        train_ratio=0.5,
        random_seed=42,
    )

    assert set(train_body_ids).isdisjoint(set(dev_body_ids))
    assert set(train_df["Body ID"].unique()).isdisjoint(set(dev_df["Body ID"].unique()))
    assert len(train_df) + len(dev_df) == len(pairs_df)


def test_split_pairs_by_body_id_is_reproducible() -> None:
    pairs_df = _sample_pairs_df()

    split_a = split_pairs_by_body_id(pairs_df, train_ratio=0.5, random_seed=42)
    split_b = split_pairs_by_body_id(pairs_df, train_ratio=0.5, random_seed=42)

    assert split_a[2] == split_b[2]
    assert split_a[3] == split_b[3]


def test_build_split_summary_reports_zero_leakage() -> None:
    pairs_df = _sample_pairs_df()
    train_df, dev_df, train_body_ids, dev_body_ids = split_pairs_by_body_id(
        pairs_df,
        train_ratio=0.5,
        random_seed=42,
    )

    summary = build_split_summary(
        train_df,
        dev_df,
        train_body_ids,
        dev_body_ids,
        random_seed=42,
        train_ratio=0.5,
    )

    assert summary["leakage_check"]["is_disjoint"] is True
    assert summary["leakage_check"]["intersection_size"] == 0
    assert summary["train_unique_bodies"] == len(train_body_ids)
    assert summary["dev_unique_bodies"] == len(dev_body_ids)


def test_split_paths_are_stable() -> None:
    project_root = Path("/tmp/example_project")
    paths = FNCSplitPaths.from_project_root(project_root)

    assert paths.train_pairs_path == project_root / "data" / "processed" / "train_pairs.csv"
    assert paths.dev_split_path == project_root / "data" / "processed" / "dev_split.csv"


def test_split_summary_is_json_serializable() -> None:
    pairs_df = _sample_pairs_df()
    train_df, dev_df, train_body_ids, dev_body_ids = split_pairs_by_body_id(
        pairs_df,
        train_ratio=DEFAULT_TRAIN_RATIO,
        random_seed=DEFAULT_RANDOM_SEED,
    )

    summary = build_split_summary(
        train_df,
        dev_df,
        train_body_ids,
        dev_body_ids,
        random_seed=DEFAULT_RANDOM_SEED,
        train_ratio=DEFAULT_TRAIN_RATIO,
    )

    dumped = json.dumps(summary)
    assert "leakage_check" in dumped

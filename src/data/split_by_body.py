"""Utilities for Body-ID-based train/dev splitting for FNC-1."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.load_fnc import VALID_STANCES

DEFAULT_TRAIN_RATIO = 0.8
DEFAULT_DEV_RATIO = 0.2
DEFAULT_RANDOM_SEED = 42


@dataclass(frozen=True)
class FNCSplitPaths:
    """Container for Stage 1 split input/output paths."""

    train_pairs_path: Path
    train_body_ids_path: Path
    dev_body_ids_path: Path
    train_split_path: Path
    dev_split_path: Path
    split_summary_path: Path

    @classmethod
    def from_project_root(cls, project_root: Path) -> "FNCSplitPaths":
        return cls(
            train_pairs_path=project_root / "data" / "processed" / "train_pairs.csv",
            train_body_ids_path=project_root / "data" / "splits" / "train_body_ids.txt",
            dev_body_ids_path=project_root / "data" / "splits" / "dev_body_ids.txt",
            train_split_path=project_root / "data" / "processed" / "train_split.csv",
            dev_split_path=project_root / "data" / "processed" / "dev_split.csv",
            split_summary_path=project_root / "results" / "split_summary.json",
        )


def load_train_pairs(path: str | Path) -> pd.DataFrame:
    """Load the merged pair-level training data."""

    df = pd.read_csv(path)
    expected_columns = ["Headline", "Body ID", "articleBody", "Stance"]
    actual_columns = list(df.columns)
    if actual_columns != expected_columns:
        raise ValueError(
            f"Unexpected columns in {path}. "
            f"Expected {expected_columns}, got {actual_columns}."
        )
    return df


def split_pairs_by_body_id(
    pairs_df: pd.DataFrame,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, list[int], list[int]]:
    """Split pair rows by unique Body ID to avoid leakage."""

    _validate_split_ratio(train_ratio)

    unique_body_ids = sorted(pairs_df["Body ID"].unique().tolist())
    train_body_ids, dev_body_ids = train_test_split(
        unique_body_ids,
        train_size=train_ratio,
        random_state=random_seed,
        shuffle=True,
    )

    train_body_ids = sorted(int(body_id) for body_id in train_body_ids)
    dev_body_ids = sorted(int(body_id) for body_id in dev_body_ids)

    train_set = set(train_body_ids)
    dev_set = set(dev_body_ids)
    assert train_set.isdisjoint(dev_set)

    train_split_df = pairs_df[pairs_df["Body ID"].isin(train_set)].copy()
    dev_split_df = pairs_df[pairs_df["Body ID"].isin(dev_set)].copy()

    _validate_no_leakage(train_split_df, dev_split_df)

    return train_split_df, dev_split_df, train_body_ids, dev_body_ids


def build_split_summary(
    train_split_df: pd.DataFrame,
    dev_split_df: pd.DataFrame,
    train_body_ids: list[int],
    dev_body_ids: list[int],
    random_seed: int = DEFAULT_RANDOM_SEED,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
) -> dict[str, Any]:
    """Create a JSON-serializable split summary."""

    train_body_set = set(train_body_ids)
    dev_body_set = set(dev_body_ids)
    leakage = sorted(train_body_set.intersection(dev_body_set))

    summary = {
        "seed": random_seed,
        "train_ratio": train_ratio,
        "dev_ratio": round(1.0 - train_ratio, 4),
        "train_pairs": int(len(train_split_df)),
        "dev_pairs": int(len(dev_split_df)),
        "train_unique_bodies": int(len(train_body_ids)),
        "dev_unique_bodies": int(len(dev_body_ids)),
        "train_label_distribution": _label_distribution(train_split_df),
        "dev_label_distribution": _label_distribution(dev_split_df),
        "leakage_check": {
            "is_disjoint": len(leakage) == 0,
            "intersection_size": len(leakage),
            "intersection_preview": leakage[:10],
        },
    }
    return summary


def save_body_ids(body_ids: list[int], out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(str(body_id) for body_id in body_ids) + "\n", encoding="utf-8")


def save_split_csv(split_df: pd.DataFrame, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(out_path, index=False)


def save_split_summary(summary: dict[str, Any], out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def _validate_split_ratio(train_ratio: float) -> None:
    if not 0 < train_ratio < 1:
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}.")


def _validate_no_leakage(train_split_df: pd.DataFrame, dev_split_df: pd.DataFrame) -> None:
    train_body_ids = set(train_split_df["Body ID"].unique().tolist())
    dev_body_ids = set(dev_split_df["Body ID"].unique().tolist())
    assert train_body_ids.isdisjoint(dev_body_ids)


def _label_distribution(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    counts = df["Stance"].value_counts().reindex(VALID_STANCES, fill_value=0)
    percentages = ((counts / len(df)) * 100).round(4)
    return {
        label: {"count": int(counts[label]), "percentage": float(percentages[label])}
        for label in VALID_STANCES
    }

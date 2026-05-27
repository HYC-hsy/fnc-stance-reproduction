"""Utilities for loading and summarizing the FNC-1 dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

VALID_STANCES = ("agree", "disagree", "discuss", "unrelated")
EXPECTED_NUM_TRAIN_PAIRS = 49_972


@dataclass(frozen=True)
class FNCPaths:
    """Container for the Stage 1 FNC-1 input and output paths."""

    raw_dir: Path
    processed_pairs_path: Path
    summary_path: Path

    @classmethod
    def from_project_root(cls, project_root: Path) -> "FNCPaths":
        raw_dir = project_root / "data" / "raw" / "fnc-1"
        processed_pairs_path = project_root / "data" / "processed" / "train_pairs.csv"
        summary_path = project_root / "results" / "data_summary.md"
        return cls(
            raw_dir=raw_dir,
            processed_pairs_path=processed_pairs_path,
            summary_path=summary_path,
        )

    @property
    def train_stances_path(self) -> Path:
        return self.raw_dir / "train_stances.csv"

    @property
    def train_bodies_path(self) -> Path:
        return self.raw_dir / "train_bodies.csv"

    @property
    def competition_test_stances_path(self) -> Path:
        return self.raw_dir / "competition_test_stances.csv"

    @property
    def competition_test_bodies_path(self) -> Path:
        return self.raw_dir / "competition_test_bodies.csv"


def load_train_stances(path: str | Path) -> pd.DataFrame:
    """Load the stance labels with a stable column order."""

    df = pd.read_csv(path)
    expected_columns = ["Headline", "Body ID", "Stance"]
    _validate_columns(df, expected_columns, path)
    return df[expected_columns]


def load_train_bodies(path: str | Path) -> pd.DataFrame:
    """Load article bodies with a stable column order."""

    df = pd.read_csv(path)
    expected_columns = ["Body ID", "articleBody"]
    _validate_columns(df, expected_columns, path)
    return df[expected_columns]


def build_train_pairs(stances_df: pd.DataFrame, bodies_df: pd.DataFrame) -> pd.DataFrame:
    """Merge train stances with bodies using Body ID."""

    return build_pairs(stances_df, bodies_df)


def build_pairs(stances_df: pd.DataFrame, bodies_df: pd.DataFrame) -> pd.DataFrame:
    """Merge any official FNC stance file with bodies using Body ID."""

    merged = stances_df.merge(bodies_df, on="Body ID", how="left", validate="many_to_one")

    if merged["articleBody"].isna().any():
        missing_body_ids = merged.loc[merged["articleBody"].isna(), "Body ID"].unique().tolist()
        preview = missing_body_ids[:10]
        raise ValueError(
            "Missing article bodies for merged rows. "
            f"Example Body IDs: {preview}"
        )

    merged = merged[["Headline", "Body ID", "articleBody", "Stance"]].copy()
    _validate_stances(merged["Stance"])
    return merged


def validate_train_pairs_shape_and_labels(pairs_df: pd.DataFrame) -> None:
    """Fail fast if the merged training pairs do not match the official FNC-1 setup."""

    actual_num_pairs = len(pairs_df)
    if actual_num_pairs != EXPECTED_NUM_TRAIN_PAIRS:
        raise ValueError(
            "Unexpected number of training pairs. "
            f"Expected {EXPECTED_NUM_TRAIN_PAIRS}, got {actual_num_pairs}."
        )

    found_labels = set(pairs_df["Stance"].unique())
    expected_labels = set(VALID_STANCES)
    if found_labels != expected_labels:
        raise ValueError(
            "Unexpected stance label set. "
            f"Expected {sorted(expected_labels)}, got {sorted(found_labels)}."
        )


def summarize_train_pairs(pairs_df: pd.DataFrame) -> dict[str, Any]:
    """Compute Stage 1 summary statistics for the merged training pairs."""

    headline_lengths = pairs_df["Headline"].fillna("").astype(str).str.split().str.len()
    body_lengths = pairs_df["articleBody"].fillna("").astype(str).str.split().str.len()

    label_counts = pairs_df["Stance"].value_counts().reindex(VALID_STANCES, fill_value=0)
    label_percentages = ((label_counts / len(pairs_df)) * 100).round(4)

    summary: dict[str, Any] = {
        "num_pairs": int(len(pairs_df)),
        "num_unique_headlines": int(pairs_df["Headline"].nunique()),
        "num_unique_bodies": int(pairs_df["Body ID"].nunique()),
        "label_counts": {label: int(count) for label, count in label_counts.items()},
        "label_percentages": {
            label: float(label_percentages[label]) for label in VALID_STANCES
        },
        "headline_length_stats": _series_stats(headline_lengths),
        "body_length_stats": _series_stats(body_lengths),
    }
    return summary


def render_summary_markdown(summary: dict[str, Any]) -> str:
    """Render a human-readable Markdown summary for reporting."""

    lines = [
        "# FNC-1 Training Data Summary",
        "",
        "## Dataset Overview",
        "",
        f"- Pairs: {summary['num_pairs']:,}",
        f"- Unique headlines: {summary['num_unique_headlines']:,}",
        f"- Unique bodies: {summary['num_unique_bodies']:,}",
        "",
        "## Label Distribution",
        "",
        "| Label | Count | Percentage |",
        "|---|---:|---:|",
    ]

    for label in VALID_STANCES:
        count = summary["label_counts"][label]
        percentage = summary["label_percentages"][label]
        lines.append(f"| {label} | {count:,} | {percentage:.4f}% |")

    lines.extend(
        [
            "",
            "## Text Length Statistics",
            "",
            "| Field | Mean | Median | Min | Max |",
            "|---|---:|---:|---:|---:|",
            _stats_row("Headline words", summary["headline_length_stats"]),
            _stats_row("Body words", summary["body_length_stats"]),
            "",
        ]
    )

    return "\n".join(lines)


def save_train_pairs(pairs_df: pd.DataFrame, out_path: str | Path) -> None:
    """Save merged pairs to CSV."""

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pairs_df.to_csv(out_path, index=False)


def save_summary_markdown(summary_markdown: str, out_path: str | Path) -> None:
    """Save the Markdown summary to disk."""

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(summary_markdown, encoding="utf-8")


def _validate_columns(df: pd.DataFrame, expected_columns: list[str], path: str | Path) -> None:
    actual_columns = list(df.columns)
    if actual_columns != expected_columns:
        raise ValueError(
            f"Unexpected columns in {path}. "
            f"Expected {expected_columns}, got {actual_columns}."
        )


def _validate_stances(stances: pd.Series) -> None:
    found = set(stances.unique())
    valid = set(VALID_STANCES)
    if not found.issubset(valid):
        invalid = sorted(found - valid)
        raise ValueError(f"Found invalid stance labels: {invalid}")


def _series_stats(series: pd.Series) -> dict[str, float]:
    return {
        "mean": float(series.mean()),
        "median": float(series.median()),
        "min": float(series.min()),
        "max": float(series.max()),
    }


def _stats_row(label: str, stats: dict[str, float]) -> str:
    return (
        f"| {label} | {stats['mean']:.2f} | {stats['median']:.2f} | "
        f"{stats['min']:.0f} | {stats['max']:.0f} |"
    )

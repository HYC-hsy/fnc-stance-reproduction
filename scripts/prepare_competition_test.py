#!/usr/bin/env python
"""Prepare the official FNC-1 competition test pairs without using them for tuning."""

from __future__ import annotations

from pathlib import Path

from src.data.load_fnc import (
    FNCPaths,
    build_pairs,
    load_train_bodies,
    load_train_stances,
    save_train_pairs,
)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    paths = FNCPaths.from_project_root(project_root)

    stances_df = load_train_stances(paths.competition_test_stances_path)
    bodies_df = load_train_bodies(paths.competition_test_bodies_path)
    competition_pairs_df = build_pairs(stances_df, bodies_df)

    out_path = project_root / "data" / "processed" / "competition_test_pairs.csv"
    save_train_pairs(competition_pairs_df, out_path)

    print(f"Saved competition test pairs to {out_path}")
    print(f"Rows: {len(competition_pairs_df):,}")
    print(f"Unique bodies: {competition_pairs_df['Body ID'].nunique():,}")


if __name__ == "__main__":
    main()

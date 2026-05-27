#!/usr/bin/env python
"""Create a Body-ID-based train/dev split for FNC-1 Stage 1."""

from __future__ import annotations

from pathlib import Path

from src.data.split_by_body import (
    DEFAULT_RANDOM_SEED,
    DEFAULT_TRAIN_RATIO,
    FNCSplitPaths,
    build_split_summary,
    load_train_pairs,
    save_body_ids,
    save_split_csv,
    save_split_summary,
    split_pairs_by_body_id,
)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    paths = FNCSplitPaths.from_project_root(project_root)

    pairs_df = load_train_pairs(paths.train_pairs_path)
    train_split_df, dev_split_df, train_body_ids, dev_body_ids = split_pairs_by_body_id(
        pairs_df,
        train_ratio=DEFAULT_TRAIN_RATIO,
        random_seed=DEFAULT_RANDOM_SEED,
    )
    summary = build_split_summary(
        train_split_df,
        dev_split_df,
        train_body_ids,
        dev_body_ids,
        random_seed=DEFAULT_RANDOM_SEED,
        train_ratio=DEFAULT_TRAIN_RATIO,
    )

    save_body_ids(train_body_ids, paths.train_body_ids_path)
    save_body_ids(dev_body_ids, paths.dev_body_ids_path)
    save_split_csv(train_split_df, paths.train_split_path)
    save_split_csv(dev_split_df, paths.dev_split_path)
    save_split_summary(summary, paths.split_summary_path)

    print(f"Saved train split to {paths.train_split_path}")
    print(f"Saved dev split to {paths.dev_split_path}")
    print(f"Saved split summary to {paths.split_summary_path}")
    print(f"Train pairs: {summary['train_pairs']:,}")
    print(f"Dev pairs: {summary['dev_pairs']:,}")
    print(f"Train unique bodies: {summary['train_unique_bodies']:,}")
    print(f"Dev unique bodies: {summary['dev_unique_bodies']:,}")
    print(f"Leakage check passed: {summary['leakage_check']['is_disjoint']}")


if __name__ == "__main__":
    main()

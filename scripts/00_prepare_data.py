#!/usr/bin/env python
"""Prepare merged FNC-1 training pairs and a dataset summary."""

from __future__ import annotations

from pathlib import Path

from src.data.load_fnc import (
    FNCPaths,
    build_train_pairs,
    load_train_bodies,
    load_train_stances,
    render_summary_markdown,
    save_summary_markdown,
    save_train_pairs,
    summarize_train_pairs,
    validate_train_pairs_shape_and_labels,
)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    paths = FNCPaths.from_project_root(project_root)

    stances_df = load_train_stances(paths.train_stances_path)
    bodies_df = load_train_bodies(paths.train_bodies_path)
    train_pairs_df = build_train_pairs(stances_df, bodies_df)
    validate_train_pairs_shape_and_labels(train_pairs_df)
    summary = summarize_train_pairs(train_pairs_df)

    save_train_pairs(train_pairs_df, paths.processed_pairs_path)
    save_summary_markdown(render_summary_markdown(summary), paths.summary_path)

    print(f"Saved merged pairs to {paths.processed_pairs_path}")
    print(f"Saved summary to {paths.summary_path}")
    print(f"Pairs: {summary['num_pairs']:,}")
    print(f"Unique headlines: {summary['num_unique_headlines']:,}")
    print(f"Unique bodies: {summary['num_unique_bodies']:,}")


if __name__ == "__main__":
    main()

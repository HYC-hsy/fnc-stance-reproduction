#!/usr/bin/env python
"""Score a prediction CSV against the official FNC-1 competition test labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.eval.metrics import classification_metrics
from src.eval.official_scorer import load_submission_csv, score_submission_files


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a prediction CSV on the official FNC-1 competition test labels."
    )
    parser.add_argument(
        "--predictions",
        required=True,
        help="Path to a CSV with columns: Headline,Body ID,Stance",
    )
    parser.add_argument(
        "--gold",
        default=str(PROJECT_ROOT / "refs" / "fnc-1" / "competition_test_stances.csv"),
        help="Path to the official competition test label CSV.",
    )
    parser.add_argument(
        "--out",
        default="",
        help="Optional path to save a JSON summary.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    score_result = score_submission_files(args.gold, args.predictions)

    gold_rows = load_submission_csv(args.gold)
    pred_rows = load_submission_csv(args.predictions)
    y_true = [row["Stance"] for row in gold_rows]
    y_pred = [row["Stance"] for row in pred_rows]
    metrics_result = classification_metrics(y_true, y_pred)

    summary = {
        "score": score_result,
        "metrics": metrics_result,
    }

    print("Competition Test Evaluation")
    print(f"Official score: {score_result['official_score']:.4f}")
    print(f"Max score: {score_result['max_score']:.4f}")
    print(f"Relative score: {score_result['relative_score']:.4f}")
    print(f"Accuracy: {metrics_result['accuracy']:.4f}")
    print(f"Macro-F1: {metrics_result['macro_f1']:.4f}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved JSON summary to {out_path}")


if __name__ == "__main__":
    main()

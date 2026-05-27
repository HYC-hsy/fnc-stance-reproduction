from pathlib import Path

import pandas as pd

from src.data.load_fnc import (
    build_train_pairs,
    render_summary_markdown,
    summarize_train_pairs,
    validate_train_pairs_shape_and_labels,
)


def test_build_train_pairs_keeps_required_columns_and_rows() -> None:
    stances_df = pd.DataFrame(
        {
            "Headline": ["h1", "h2"],
            "Body ID": [1, 2],
            "Stance": ["agree", "unrelated"],
        }
    )
    bodies_df = pd.DataFrame(
        {
            "Body ID": [1, 2],
            "articleBody": ["body one", "body two"],
        }
    )

    result = build_train_pairs(stances_df, bodies_df)

    assert list(result.columns) == ["Headline", "Body ID", "articleBody", "Stance"]
    assert len(result) == 2
    assert result.loc[0, "articleBody"] == "body one"


def test_build_train_pairs_raises_on_missing_body() -> None:
    stances_df = pd.DataFrame(
        {
            "Headline": ["h1"],
            "Body ID": [99],
            "Stance": ["agree"],
        }
    )
    bodies_df = pd.DataFrame(
        {
            "Body ID": [1],
            "articleBody": ["body one"],
        }
    )

    try:
        build_train_pairs(stances_df, bodies_df)
    except ValueError as exc:
        assert "Missing article bodies" in str(exc)
    else:
        raise AssertionError("Expected ValueError for missing article body")


def test_summary_and_markdown_render_expected_sections() -> None:
    pairs_df = pd.DataFrame(
        {
            "Headline": ["one title", "two title", "three title"],
            "Body ID": [1, 2, 2],
            "articleBody": ["alpha beta", "gamma delta epsilon", "gamma delta epsilon"],
            "Stance": ["agree", "discuss", "unrelated"],
        }
    )

    summary = summarize_train_pairs(pairs_df)
    markdown = render_summary_markdown(summary)

    assert summary["num_pairs"] == 3
    assert summary["num_unique_bodies"] == 2
    assert summary["label_counts"]["agree"] == 1
    assert "## Label Distribution" in markdown
    assert "| agree | 1 |" in markdown


def test_project_root_paths_are_stable() -> None:
    project_root = Path("/tmp/example_project")
    from src.data.load_fnc import FNCPaths

    paths = FNCPaths.from_project_root(project_root)

    assert paths.train_stances_path == project_root / "data" / "raw" / "fnc-1" / "train_stances.csv"
    assert paths.processed_pairs_path == project_root / "data" / "processed" / "train_pairs.csv"


def test_validate_train_pairs_shape_and_labels_rejects_wrong_shape() -> None:
    pairs_df = pd.DataFrame(
        {
            "Headline": ["h1"],
            "Body ID": [1],
            "articleBody": ["body one"],
            "Stance": ["agree"],
        }
    )

    try:
        validate_train_pairs_shape_and_labels(pairs_df)
    except ValueError as exc:
        assert "Unexpected number of training pairs" in str(exc)
    else:
        raise AssertionError("Expected ValueError for wrong pair count")


def test_validate_train_pairs_shape_and_labels_rejects_wrong_labels() -> None:
    rows = 49_972
    pairs_df = pd.DataFrame(
        {
            "Headline": ["h1"] * rows,
            "Body ID": list(range(rows)),
            "articleBody": ["body"] * rows,
            "Stance": ["agree"] * (rows - 1) + ["invalid_label"],
        }
    )

    try:
        validate_train_pairs_shape_and_labels(pairs_df)
    except ValueError as exc:
        assert "Unexpected stance label set" in str(exc)
    else:
        raise AssertionError("Expected ValueError for wrong label set")

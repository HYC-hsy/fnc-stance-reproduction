"""TF-IDF feature utilities for FNC-1 traditional baselines."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class TfidfFeatureConfig:
    lowercase: bool = True
    stop_words: str | None = "english"
    ngram_range: tuple[int, int] = (1, 2)
    max_features: int = 50_000
    min_df: int = 2
    sublinear_tf: bool = True

    def to_vectorizer_kwargs(self) -> dict[str, Any]:
        return asdict(self)


def build_pair_text(df: pd.DataFrame) -> pd.Series:
    """Create the headline-body text representation used by Stage 1 baselines."""

    required_columns = ["Headline", "articleBody"]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for pair text construction: {missing}")

    headline = df["Headline"].fillna("").astype(str).str.strip()
    body = df["articleBody"].fillna("").astype(str).str.strip()
    return headline + " [SEP] " + body


def make_tfidf_vectorizer(config: TfidfFeatureConfig | None = None) -> TfidfVectorizer:
    """Instantiate the Stage 1 TF-IDF vectorizer."""

    config = config or TfidfFeatureConfig()
    return TfidfVectorizer(**config.to_vectorizer_kwargs())

"""UCL-style feature extraction for FNC-1 Stage 2 reproduction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.feature_extraction import text as sklearn_text
from sklearn.metrics.pairwise import cosine_similarity


UCL_CUSTOM_STOP_WORDS = [
    "a", "about", "above", "across", "after", "afterwards", "again", "against", "all",
    "almost", "alone", "along", "already", "also", "although", "always", "am", "among",
    "amongst", "amoungst", "amount", "an", "and", "another", "any", "anyhow", "anyone",
    "anything", "anyway", "anywhere", "are", "around", "as", "at", "back", "be", "became",
    "because", "become", "becomes", "becoming", "been", "before", "beforehand", "behind",
    "being", "below", "beside", "besides", "between", "beyond", "bill", "both", "bottom",
    "but", "by", "call", "can", "co", "con", "could", "cry", "de", "describe", "detail",
    "do", "done", "down", "due", "during", "each", "eg", "eight", "either", "eleven",
    "else", "elsewhere", "empty", "enough", "etc", "even", "ever", "every", "everyone",
    "everything", "everywhere", "except", "few", "fifteen", "fifty", "fill", "find",
    "fire", "first", "five", "for", "former", "formerly", "forty", "found", "four",
    "from", "front", "full", "further", "get", "give", "go", "had", "has", "have", "he",
    "hence", "her", "here", "hereafter", "hereby", "herein", "hereupon", "hers",
    "herself", "him", "himself", "his", "how", "however", "hundred", "i", "ie", "if", "in",
    "inc", "indeed", "interest", "into", "is", "it", "its", "itself", "keep", "last",
    "latter", "latterly", "least", "less", "ltd", "made", "many", "may", "me", "meanwhile",
    "might", "mill", "mine", "more", "moreover", "most", "mostly", "move", "much", "must",
    "my", "myself", "name", "namely", "neither", "nevertheless", "next", "nine", "nobody",
    "now", "nowhere", "of", "off", "often", "on", "once", "one", "only", "onto", "or",
    "other", "others", "otherwise", "our", "ours", "ourselves", "out", "over", "own",
    "part", "per", "perhaps", "please", "put", "rather", "re", "same", "see", "serious",
    "several", "she", "should", "show", "side", "since", "sincere", "six", "sixty", "so",
    "some", "somehow", "someone", "something", "sometime", "sometimes", "somewhere",
    "still", "such", "system", "take", "ten", "than", "that", "the", "their", "them",
    "themselves", "then", "thence", "there", "thereafter", "thereby", "therefore",
    "therein", "thereupon", "these", "they", "thick", "thin", "third", "this", "those",
    "though", "three", "through", "throughout", "thru", "thus", "to", "together", "too",
    "top", "toward", "towards", "twelve", "twenty", "two", "un", "under", "until", "up",
    "upon", "us", "very", "via", "was", "we", "well", "were", "what", "whatever", "when",
    "whence", "whenever", "where", "whereafter", "whereas", "whereby", "wherein",
    "whereupon", "wherever", "whether", "which", "while", "whither", "who", "whoever",
    "whole", "whom", "whose", "why", "will", "with", "within", "without", "would", "yet",
    "you", "your", "yours", "yourself", "yourselves",
]

REQUIRED_COLUMNS = ["Headline", "Body ID", "articleBody", "Stance"]


@dataclass(frozen=True)
class UCLFeatureConfig:
    lim_unigram: int = 5_000
    use_test_in_tfidf_vocab: bool = False
    tf_stop_words_mode: str = "ucl_custom"
    tfidf_stop_words_mode: str = "ucl_custom"
    tf_l2_normalize: bool = True


@dataclass
class UCLFittedObjects:
    count_vectorizer: CountVectorizer
    tfreq_transformer: TfidfTransformer | None
    tfidf_vectorizer: TfidfVectorizer
    config: UCLFeatureConfig
    feature_dim: int
    tf_vocabulary_size: int
    tfidf_vocabulary_size: int


def build_ucl_feature_matrices(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    config: UCLFeatureConfig | None = None,
) -> dict[str, Any]:
    """Fit UCL-style feature objects on train and transform train/eval rows."""

    config = config or UCLFeatureConfig()
    fitted_objects = fit_ucl_feature_objects(train_df, eval_df, config=config)
    x_train = make_ucl_features(train_df, fitted_objects)
    x_eval = make_ucl_features(eval_df, fitted_objects)
    return {
        "X_train": x_train,
        "X_eval": x_eval,
        "y_train": train_df["Stance"].tolist(),
        "y_eval": eval_df["Stance"].tolist(),
        "fitted_objects": fitted_objects,
        "feature_dim": fitted_objects.feature_dim,
    }


def fit_ucl_feature_objects(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame | None = None,
    *,
    config: UCLFeatureConfig | None = None,
) -> UCLFittedObjects:
    """Fit UCL-style vectorizers using the train split and optional eval texts."""

    config = config or UCLFeatureConfig()
    _validate_ucl_config(config)
    _validate_ucl_input_df(train_df)
    if eval_df is not None:
        _validate_ucl_input_df(eval_df)

    train_headlines = _unique_headlines(train_df)
    train_bodies = _unique_bodies(train_df)

    count_vectorizer = CountVectorizer(
        max_features=config.lim_unigram,
        stop_words=_resolve_stop_words(config.tf_stop_words_mode),
    )
    count_vectorizer.fit(train_headlines + train_bodies)

    tfreq_transformer: TfidfTransformer | None
    if config.tf_l2_normalize:
        train_bow = count_vectorizer.transform(train_headlines + train_bodies)
        tfreq_transformer = TfidfTransformer(use_idf=False).fit(train_bow)
    else:
        tfreq_transformer = None

    tfidf_training_text = train_headlines + train_bodies
    if config.use_test_in_tfidf_vocab and eval_df is not None:
        tfidf_training_text = tfidf_training_text + _unique_headlines(eval_df) + _unique_bodies(eval_df)

    tfidf_vectorizer = TfidfVectorizer(
        max_features=config.lim_unigram,
        stop_words=_resolve_stop_words(config.tfidf_stop_words_mode),
    )
    tfidf_vectorizer.fit(tfidf_training_text)

    feature_dim = (2 * len(count_vectorizer.vocabulary_)) + 1
    return UCLFittedObjects(
        count_vectorizer=count_vectorizer,
        tfreq_transformer=tfreq_transformer,
        tfidf_vectorizer=tfidf_vectorizer,
        config=config,
        feature_dim=feature_dim,
        tf_vocabulary_size=len(count_vectorizer.vocabulary_),
        tfidf_vocabulary_size=len(tfidf_vectorizer.vocabulary_),
    )


def make_ucl_features(df: pd.DataFrame, fitted_objects: UCLFittedObjects) -> np.ndarray:
    """Transform pair rows into UCL-style dense feature vectors."""

    _validate_ucl_input_df(df)

    headline_tf_cache: dict[str, np.ndarray] = {}
    headline_tfidf_cache: dict[str, np.ndarray] = {}
    body_tf_cache: dict[int, np.ndarray] = {}
    body_tfidf_cache: dict[int, np.ndarray] = {}
    feature_rows: list[np.ndarray] = []

    pair_rows = df.loc[:, ["Headline", "Body ID", "articleBody"]].itertuples(
        index=False,
        name=None,
    )
    for headline, body_id, article_body in pair_rows:
        headline = str(headline)
        body_id = int(body_id)
        article_body = str(article_body)

        head_tf = headline_tf_cache.get(headline)
        if head_tf is None:
            head_tf = _transform_tf([headline], fitted_objects)
            headline_tf_cache[headline] = head_tf

        head_tfidf = headline_tfidf_cache.get(headline)
        if head_tfidf is None:
            head_tfidf = fitted_objects.tfidf_vectorizer.transform([headline]).toarray()
            headline_tfidf_cache[headline] = head_tfidf

        body_tf = body_tf_cache.get(body_id)
        if body_tf is None:
            body_tf = _transform_tf([article_body], fitted_objects)
            body_tf_cache[body_id] = body_tf

        body_tfidf = body_tfidf_cache.get(body_id)
        if body_tfidf is None:
            body_tfidf = fitted_objects.tfidf_vectorizer.transform([article_body]).toarray()
            body_tfidf_cache[body_id] = body_tfidf

        cosine_feature = cosine_similarity(head_tfidf, body_tfidf)[0].reshape(1, 1)
        feature_row = np.squeeze(np.c_[head_tf, body_tf, cosine_feature]).astype(np.float32, copy=False)
        feature_rows.append(feature_row)

    if not feature_rows:
        return np.empty((0, fitted_objects.feature_dim), dtype=np.float32)

    features = np.vstack(feature_rows)
    if features.shape[1] != fitted_objects.feature_dim:
        raise ValueError(
            f"Unexpected UCL feature dimension. Expected {fitted_objects.feature_dim}, "
            f"got {features.shape[1]}."
        )
    return features


def _transform_tf(texts: list[str], fitted_objects: UCLFittedObjects) -> np.ndarray:
    bow = fitted_objects.count_vectorizer.transform(texts)
    if fitted_objects.tfreq_transformer is None:
        return bow.toarray()
    return fitted_objects.tfreq_transformer.transform(bow).toarray()


def _unique_headlines(df: pd.DataFrame) -> list[str]:
    return df["Headline"].fillna("").astype(str).drop_duplicates().tolist()


def _unique_bodies(df: pd.DataFrame) -> list[str]:
    body_df = df.loc[:, ["Body ID", "articleBody"]].drop_duplicates(subset=["Body ID"])
    return body_df["articleBody"].fillna("").astype(str).tolist()


def _resolve_stop_words(mode: str) -> list[str] | frozenset[str] | None:
    if mode == "ucl_custom":
        return UCL_CUSTOM_STOP_WORDS
    if mode == "sklearn_english":
        return sklearn_text.ENGLISH_STOP_WORDS
    if mode == "none":
        return None
    raise ValueError(
        f"Unsupported stop word mode: {mode}. "
        "Expected one of: 'ucl_custom', 'sklearn_english', 'none'."
    )


def _validate_ucl_config(config: UCLFeatureConfig) -> None:
    if config.lim_unigram <= 0:
        raise ValueError(f"lim_unigram must be positive, got {config.lim_unigram}.")
    _resolve_stop_words(config.tf_stop_words_mode)
    _resolve_stop_words(config.tfidf_stop_words_mode)


def _validate_ucl_input_df(df: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for UCL features: {missing}")

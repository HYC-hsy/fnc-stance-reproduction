import numpy as np
import pandas as pd

from src.features.ucl_features import (
    UCLFeatureConfig,
    build_ucl_feature_matrices,
    fit_ucl_feature_objects,
    make_ucl_features,
)


def _sample_train_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Headline": [
                "alpha beta",
                "beta gamma",
                "delta epsilon",
                "zeta eta",
            ],
            "Body ID": [1, 2, 3, 4],
            "articleBody": [
                "alpha omega",
                "gamma theta",
                "delta iota",
                "eta kappa",
            ],
            "Stance": ["agree", "disagree", "discuss", "unrelated"],
        }
    )


def _sample_eval_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Headline": [
                "novelterm",
                "alpha beta",
            ],
            "Body ID": [10, 11],
            "articleBody": [
                "novelterm novelterm",
                "alpha beta body",
            ],
            "Stance": ["discuss", "agree"],
        }
    )


def test_build_ucl_feature_matrices_returns_expected_dimension() -> None:
    result = build_ucl_feature_matrices(
        _sample_train_df(),
        _sample_eval_df(),
        config=UCLFeatureConfig(lim_unigram=5, tf_stop_words_mode="none", tfidf_stop_words_mode="none"),
    )

    assert result["X_train"].shape == (4, 11)
    assert result["X_eval"].shape == (2, 11)
    assert result["feature_dim"] == 11
    assert result["fitted_objects"].feature_dim == 11


def test_make_ucl_features_is_repeatable_for_same_inputs() -> None:
    train_df = _sample_train_df()
    eval_df = _sample_eval_df()
    fitted_objects = fit_ucl_feature_objects(
        train_df,
        eval_df,
        config=UCLFeatureConfig(lim_unigram=6, tf_stop_words_mode="none", tfidf_stop_words_mode="none"),
    )

    x_first = make_ucl_features(eval_df, fitted_objects)
    x_second = make_ucl_features(eval_df, fitted_objects)

    assert x_first.shape == x_second.shape
    assert np.allclose(x_first, x_second)


def test_use_test_in_tfidf_vocab_changes_cosine_when_eval_has_unseen_terms() -> None:
    train_df = _sample_train_df()
    eval_df = _sample_eval_df().iloc[:1].copy()

    train_only = build_ucl_feature_matrices(
        train_df,
        eval_df,
        config=UCLFeatureConfig(
            lim_unigram=20,
            use_test_in_tfidf_vocab=False,
            tf_stop_words_mode="none",
            tfidf_stop_words_mode="none",
        ),
    )
    train_plus_eval = build_ucl_feature_matrices(
        train_df,
        eval_df,
        config=UCLFeatureConfig(
            lim_unigram=20,
            use_test_in_tfidf_vocab=True,
            tf_stop_words_mode="none",
            tfidf_stop_words_mode="none",
        ),
    )

    cosine_train_only = train_only["X_eval"][0, -1]
    cosine_train_plus_eval = train_plus_eval["X_eval"][0, -1]

    assert cosine_train_only == 0.0
    assert cosine_train_plus_eval > cosine_train_only


def test_ucl_custom_stop_words_keep_negation_words() -> None:
    fitted_objects = fit_ucl_feature_objects(
        _sample_train_df(),
        _sample_eval_df(),
        config=UCLFeatureConfig(lim_unigram=20),
    )

    stop_words = set(fitted_objects.count_vectorizer.stop_words)
    assert "not" not in stop_words
    assert "no" not in stop_words
    assert "nor" not in stop_words

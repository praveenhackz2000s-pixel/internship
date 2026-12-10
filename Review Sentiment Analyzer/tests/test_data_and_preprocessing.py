"""Tests for dataset loading, validation, and text preprocessing."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import ID_TO_LABEL, LABEL_COLUMN, TEXT_COLUMN
from src.data.loader import inspect_splits, load_dataset_splits, validate_split_dataframe
from src.preprocessing.text_cleaner import clean_text, preprocess_dataframe


def test_load_dataset_splits_preserves_original_sizes() -> None:
    splits = load_dataset_splits(download_if_missing=False)
    assert set(splits.keys()) == {"train", "validation", "test"}
    assert len(splits["train"]) == 279
    assert len(splits["validation"]) == 93
    assert len(splits["test"]) == 94


def test_columns_and_label_mapping() -> None:
    splits = load_dataset_splits(download_if_missing=False)
    for split_name, df in splits.items():
        assert TEXT_COLUMN in df.columns
        assert LABEL_COLUMN in df.columns
        assert "sentiment" in df.columns
        assert set(df[LABEL_COLUMN].unique()).issubset({0, 1, 2})
        for label_id, expected_sentiment in ID_TO_LABEL.items():
            matched = df[df[LABEL_COLUMN] == label_id]["sentiment"].unique().tolist()
            if matched:
                assert matched == [expected_sentiment], f"Mismatch in {split_name}"


def test_validate_split_dataframe_rejects_invalid_labels() -> None:
    bad_df = pd.DataFrame({TEXT_COLUMN: ["great stay"], LABEL_COLUMN: [99]})
    with pytest.raises(ValueError, match="unexpected label IDs"):
        validate_split_dataframe(bad_df, "bad_split")


def test_inspect_splits_counts_and_leakage_check() -> None:
    splits = load_dataset_splits(download_if_missing=False)
    stats = inspect_splits(splits)
    assert stats["total_reviews"] == 466
    assert stats["overall_missing_values"] == {"text": 0, "labels": 0}
    assert stats["overall_empty_reviews"] == 0
    assert stats["overall_class_distribution"]["Negative"]["count"] == 57
    assert stats["overall_class_distribution"]["Neutral"]["count"] == 54
    assert stats["overall_class_distribution"]["Positive"]["count"] == 355
    assert stats["cross_split_text_overlap"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }


def test_clean_text_handles_missing_and_empty_values() -> None:
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""
    assert clean_text("   \n\t  ") == ""


def test_clean_text_removes_html_urls_and_extra_whitespace() -> None:
    raw = "  <p>Great &amp; clean room!</p>  Visit https://example.com/hotel  for   more.  "
    cleaned = clean_text(raw)
    assert "<p>" not in cleaned
    assert "https://example.com/hotel" not in cleaned
    assert cleaned == "great & clean room! visit for more."


def test_clean_text_preserves_negations_and_sentiment_cues() -> None:
    raw = "The manager didn’t help, not good at all! Never coming back, no thanks :)"
    cleaned = clean_text(raw)
    for token in ["didn't", "not", "never", "no", "good", "!", ":)"]:
        assert token in cleaned


def test_preprocess_dataframe_does_not_mutate_or_drop_rows() -> None:
    df = pd.DataFrame({TEXT_COLUMN: ["Good stay", None, "Not bad"], LABEL_COLUMN: [2, 1, 1]})
    original_cols = list(df.columns)
    processed = preprocess_dataframe(df)
    assert list(df.columns) == original_cols
    assert len(processed) == len(df)
    assert processed["cleaned_text"].tolist() == ["good stay", "", "not bad"]

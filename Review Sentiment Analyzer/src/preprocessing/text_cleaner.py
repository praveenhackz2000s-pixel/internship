"""Reusable text preprocessing utilities for customer review sentiment analysis.

Designed to normalize noisy formatting (HTML tags, URLs, extra whitespace,
curly quotes) while preserving negation words (e.g., "not", "never", "no"),
meaningful punctuation, and sentiment-carrying expressions.
"""

from __future__ import annotations

import html
import re
from typing import Any

import pandas as pd

from src.config import TEXT_COLUMN

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: Any, *, lowercase: bool = True) -> str:
    """Clean a single review string without stripping sentiment signals.

    Operations:
    1. Convert null/NaN/non-string values safely to an empty string or string.
    2. Decode HTML entities and remove HTML tags.
    3. Remove URLs while keeping surrounding text intact.
    4. Normalize curly apostrophes and quotes to ASCII equivalents.
    5. Collapse repeated whitespace and strip leading/trailing spaces.
    6. Optionally lowercase text (negations and punctuation are preserved).
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    cleaned = str(text)
    if not cleaned.strip():
        return ""

    # Decode HTML entities (e.g., &amp; -> &) and strip HTML tags
    cleaned = html.unescape(cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)

    # Remove URLs
    cleaned = _URL_RE.sub(" ", cleaned)

    # Normalize curly quotes / apostrophes so contractions like didn’t -> didn't
    cleaned = (
        cleaned.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )

    # Collapse whitespace
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    if lowercase:
        cleaned = cleaned.lower()

    return cleaned


def preprocess_dataframe(
    df: pd.DataFrame,
    *,
    text_column: str = TEXT_COLUMN,
    output_column: str = "cleaned_text",
    lowercase: bool = True,
) -> pd.DataFrame:
    """Return a copy of *df* with a cleaned text column added.

    Does not mutate the input DataFrame or drop rows silently.
    """
    if text_column not in df.columns:
        raise KeyError(f"Expected text column '{text_column}' not found in DataFrame.")

    result = df.copy()
    result[output_column] = result[text_column].apply(
        lambda val: clean_text(val, lowercase=lowercase)
    )
    return result

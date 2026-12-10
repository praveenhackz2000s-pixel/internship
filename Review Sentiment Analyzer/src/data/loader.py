"""Dataset loading, validation, and exploratory analysis for sabulaban/reviews_sentiment.

Preserves the original trainFull.csv, valFull.csv, and testFull.csv splits
without modifying the raw files or leaking validation/test data into preprocessing.
"""

from __future__ import annotations

import json
import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

# Ensure Matplotlib uses a writable config/cache directory in restricted environments
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import (
    ARTIFACTS_DIR,
    DATASET_BASE_URL,
    DATASET_STATS_PATH,
    ID_TO_LABEL,
    LABEL_COLUMN,
    PLOTS_DIR,
    RAW_DATA_DIR,
    SENTIMENT_LABELS,
    SPLIT_FILES,
    TEXT_COLUMN,
)


def download_raw_splits(raw_dir: Path = RAW_DATA_DIR, force: bool = False) -> dict[str, Path]:
    """Download the original CSV split files to *raw_dir* without modifying them."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split_name, filename in SPLIT_FILES.items():
        dest = raw_dir / filename
        if force or not dest.exists():
            url = f"{DATASET_BASE_URL}/{filename}"
            raw_bytes = urllib.request.urlopen(url, timeout=30).read()
            dest.write_bytes(raw_bytes)
        paths[split_name] = dest
    return paths


def validate_split_dataframe(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Validate required columns, dtypes, and label values for a split DataFrame."""
    expected_cols = {TEXT_COLUMN, LABEL_COLUMN}
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Split '{split_name}' is missing required columns: {sorted(missing_cols)}"
        )

    if not (pd.api.types.is_string_dtype(df[TEXT_COLUMN]) or pd.api.types.is_object_dtype(df[TEXT_COLUMN])):
        raise TypeError(
            f"Split '{split_name}' column '{TEXT_COLUMN}' has unexpected dtype: {df[TEXT_COLUMN].dtype}"
        )

    if not pd.api.types.is_integer_dtype(df[LABEL_COLUMN]):
        raise TypeError(
            f"Split '{split_name}' column '{LABEL_COLUMN}' must be integer, got {df[LABEL_COLUMN].dtype}"
        )

    unique_labels = set(df[LABEL_COLUMN].dropna().unique().tolist())
    invalid_labels = unique_labels - set(ID_TO_LABEL.keys())
    if invalid_labels:
        raise ValueError(
            f"Split '{split_name}' contains unexpected label IDs: {sorted(invalid_labels)}"
        )

    validated = df.copy()
    validated["sentiment"] = validated[LABEL_COLUMN].map(ID_TO_LABEL)
    return validated


def load_dataset_splits(
    raw_dir: Path = RAW_DATA_DIR,
    download_if_missing: bool = True,
) -> dict[str, pd.DataFrame]:
    """Load train, validation, and test splits while preserving original split boundaries."""
    if download_if_missing:
        split_paths = download_raw_splits(raw_dir=raw_dir, force=False)
    else:
        split_paths = {
            split_name: raw_dir / filename
            for split_name, filename in SPLIT_FILES.items()
        }

    splits: dict[str, pd.DataFrame] = {}
    for split_name, path in split_paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Dataset split file not found: {path}")
        df = pd.read_csv(path)
        splits[split_name] = validate_split_dataframe(df, split_name)
    return splits


def _class_distribution(df: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Compute counts and percentages for each sentiment class."""
    total = len(df)
    counts = df["sentiment"].value_counts().to_dict()
    dist: dict[str, dict[str, float | int]] = {}
    for label in SENTIMENT_LABELS:
        count = int(counts.get(label, 0))
        pct = round((count / total) * 100, 2) if total > 0 else 0.0
        dist[label] = {"count": count, "percentage": pct}
    return dist


def _length_stats(series: pd.Series) -> dict[str, float | int]:
    """Compute min, mean, median, max, and std for a numeric length series."""
    if series.empty:
        return {"min": 0, "mean": 0.0, "median": 0.0, "max": 0, "std": 0.0}
    return {
        "min": int(series.min()),
        "mean": round(float(series.mean()), 2),
        "median": round(float(series.median()), 2),
        "max": int(series.max()),
        "std": round(float(series.std(ddof=1)), 2) if len(series) > 1 else 0.0,
    }


def inspect_splits(splits: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Compute dataset quality, class distribution, and review length statistics."""
    per_split: dict[str, Any] = {}
    combined_frames: list[pd.DataFrame] = []

    for split_name, df in splits.items():
        text_series = df[TEXT_COLUMN].fillna("").astype(str)
        empty_reviews = int((text_series.str.strip() == "").sum())
        missing_values = {col: int(df[col].isna().sum()) for col in [TEXT_COLUMN, LABEL_COLUMN]}
        dup_texts = int(df.duplicated(subset=[TEXT_COLUMN]).sum())
        dup_pairs = int(df.duplicated(subset=[TEXT_COLUMN, LABEL_COLUMN]).sum())

        char_lengths = text_series.str.len()
        word_counts = text_series.str.split().str.len()

        per_split[split_name] = {
            "num_rows": int(len(df)),
            "dtypes": {col: str(df[col].dtype) for col in [TEXT_COLUMN, LABEL_COLUMN]},
            "missing_values": missing_values,
            "empty_reviews": empty_reviews,
            "duplicate_texts": dup_texts,
            "duplicate_pairs": dup_pairs,
            "class_distribution": _class_distribution(df),
            "char_length_stats": _length_stats(char_lengths),
            "word_count_stats": _length_stats(word_counts),
        }

        frame_copy = df.copy()
        frame_copy["split"] = split_name
        combined_frames.append(frame_copy)

    combined_df = pd.concat(combined_frames, ignore_index=True)
    combined_texts = combined_df[TEXT_COLUMN].fillna("").astype(str)

    # Check cross-split exact text overlap (without altering any split)
    train_texts = set(splits["train"][TEXT_COLUMN].dropna().astype(str))
    val_texts = set(splits["validation"][TEXT_COLUMN].dropna().astype(str))
    test_texts = set(splits["test"][TEXT_COLUMN].dropna().astype(str))

    return {
        "total_reviews": int(len(combined_df)),
        "splits": per_split,
        "overall_class_distribution": _class_distribution(combined_df),
        "overall_missing_values": {
            col: int(combined_df[col].isna().sum()) for col in [TEXT_COLUMN, LABEL_COLUMN]
        },
        "overall_empty_reviews": int((combined_texts.str.strip() == "").sum()),
        "overall_duplicate_texts": int(combined_df.duplicated(subset=[TEXT_COLUMN]).sum()),
        "overall_duplicate_pairs": int(
            combined_df.duplicated(subset=[TEXT_COLUMN, LABEL_COLUMN]).sum()
        ),
        "cross_split_text_overlap": {
            "train_val": len(train_texts & val_texts),
            "train_test": len(train_texts & test_texts),
            "val_test": len(val_texts & test_texts),
        },
        "overall_char_length_stats": _length_stats(combined_texts.str.len()),
        "overall_word_count_stats": _length_stats(combined_texts.str.split().str.len()),
    }


def generate_eda_plots(
    splits: dict[str, pd.DataFrame],
    plots_dir: Path = PLOTS_DIR,
) -> list[Path]:
    """Generate and save EDA visualizations into *plots_dir*."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    palette = {"Negative": "#dc2626", "Neutral": "#d97706", "Positive": "#16a34a"}

    combined = pd.concat(
        [df.assign(split=name) for name, df in splits.items()],
        ignore_index=True,
    )
    combined["word_count"] = combined[TEXT_COLUMN].fillna("").astype(str).str.split().str.len()

    saved_paths: list[Path] = []

    # 1. Overall sentiment distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = combined["sentiment"].value_counts().reindex(SENTIMENT_LABELS, fill_value=0)
    bars = ax.bar(
        counts.index,
        counts.values,
        color=[palette[lbl] for lbl in counts.index],
        edgecolor="#1f2937",
        linewidth=0.6,
    )
    total = len(combined)
    for bar, count in zip(bars, counts.values):
        pct = (count / total) * 100 if total else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Overall Sentiment Distribution (sabulaban/reviews_sentiment)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Sentiment Class")
    ax.set_ylabel("Number of Reviews")
    ax.set_ylim(0, max(counts.values) * 1.15 if len(counts) else 10)
    fig.tight_layout()
    p1 = plots_dir / "sentiment_distribution_overall.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Sentiment distribution by dataset split
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.countplot(
        data=combined,
        x="split",
        hue="sentiment",
        order=["train", "validation", "test"],
        hue_order=SENTIMENT_LABELS,
        palette=palette,
        ax=ax,
    )
    ax.set_title("Sentiment Distribution by Dataset Split", fontsize=12, fontweight="bold")
    ax.set_xlabel("Dataset Split")
    ax.set_ylabel("Number of Reviews")
    ax.legend(title="Sentiment")
    for container in ax.containers:
        ax.bar_label(container, fontsize=9, padding=2)
    fig.tight_layout()
    p2 = plots_dir / "sentiment_distribution_by_split.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Review length distribution (word count)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.histplot(
        data=combined,
        x="word_count",
        hue="sentiment",
        hue_order=SENTIMENT_LABELS,
        palette=palette,
        bins=25,
        kde=True,
        alpha=0.45,
        ax=ax,
    )
    ax.set_title("Review Word Count Distribution by Sentiment", fontsize=12, fontweight="bold")
    ax.set_xlabel("Word Count")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    p3 = plots_dir / "review_length_distribution.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(p3)

    return saved_paths


def save_dataset_stats(stats: dict[str, Any], path: Path = DATASET_STATS_PATH) -> Path:
    """Persist dataset inspection statistics as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return path


def main() -> None:
    """Run dataset loading, inspection, statistics export, and EDA plotting."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_dataset_splits()
    stats = inspect_splits(splits)
    stats_path = save_dataset_stats(stats)
    plot_paths = generate_eda_plots(splits)

    print(f"Total reviews: {stats['total_reviews']}")
    for split_name, info in stats["splits"].items():
        print(f"  {split_name}: {info['num_rows']} rows | dist={info['class_distribution']}")
    print(f"Overall distribution: {stats['overall_class_distribution']}")
    print(f"Saved stats to: {stats_path}")
    print("Saved plots:")
    for p in plot_paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()

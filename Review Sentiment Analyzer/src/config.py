"""Centralized configuration for the Review Sentiment Analysis application."""

from pathlib import Path

# Project root and key directories
BASE_DIR: Path = Path(__file__).resolve().parent.parent
SRC_DIR: Path = BASE_DIR / "src"
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
ARTIFACTS_DIR: Path = BASE_DIR / "artifacts"
PLOTS_DIR: Path = ARTIFACTS_DIR / "plots"
FRONTEND_DIR: Path = BASE_DIR / "frontend"
TESTS_DIR: Path = BASE_DIR / "tests"

# Saved ML artifacts
MODEL_PATH: Path = ARTIFACTS_DIR / "best_model.joblib"
VECTORIZER_PATH: Path = ARTIFACTS_DIR / "tfidf_vectorizer.joblib"
METRICS_PATH: Path = ARTIFACTS_DIR / "model_metrics.json"
TEST_METRICS_PATH: Path = ARTIFACTS_DIR / "test_evaluation.json"
DATASET_STATS_PATH: Path = ARTIFACTS_DIR / "dataset_stats.json"

# Hugging Face dataset configuration (preserving original splits)
DATASET_REPO: str = "sabulaban/reviews_sentiment"
DATASET_BASE_URL: str = (
    f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main"
)
SPLIT_FILES: dict[str, str] = {
    "train": "trainFull.csv",
    "validation": "valFull.csv",
    "test": "testFull.csv",
}
TEXT_COLUMN: str = "text"
LABEL_COLUMN: str = "labels"

# Label mappings verified from sabulaban/reviews_sentiment
ID_TO_LABEL: dict[int, str] = {
    0: "Negative",
    1: "Neutral",
    2: "Positive",
}
LABEL_TO_ID: dict[str, int] = {
    "Negative": 0,
    "Neutral": 1,
    "Positive": 2,
}
SENTIMENT_LABELS: list[str] = ["Negative", "Neutral", "Positive"]

# Reproducibility
RANDOM_SEED: int = 42

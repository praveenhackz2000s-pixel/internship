"""Service layer for loading ML artifacts and running sentiment predictions."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import (
    ID_TO_LABEL,
    METRICS_PATH,
    MODEL_PATH,
    SENTIMENT_LABELS,
    TEST_METRICS_PATH,
    VECTORIZER_PATH,
)
from src.preprocessing.text_cleaner import clean_text

logger = logging.getLogger(__name__)


class ModelNotLoadedError(RuntimeError):
    """Raised when prediction or model-info is requested before artifacts are loaded."""


class SentimentService:
    """Manages ML artifact lifecycle and executes single, batch, and CSV predictions."""

    def __init__(self) -> None:
        self.model: Any | None = None
        self.vectorizer: Any | None = None
        self.model_metrics: dict[str, Any] | None = None
        self.test_evaluation: dict[str, Any] | None = None
        self.load_error: str | None = None

    @property
    def is_ready(self) -> bool:
        """Return True when the model and vectorizer loaded without errors."""
        return (
            self.model is not None
            and self.vectorizer is not None
            and self.load_error is None
        )

    @property
    def metrics_loaded(self) -> bool:
        """Return True when both validation and test metrics JSONs are loaded."""
        return self.model_metrics is not None and self.test_evaluation is not None

    def load_artifacts(
        self,
        model_path: Path | None = None,
        vectorizer_path: Path | None = None,
        metrics_path: Path | None = None,
        test_metrics_path: Path | None = None,
    ) -> None:
        """Load model, vectorizer, and evaluation metrics without crashing on failure."""
        self.model = None
        self.vectorizer = None
        self.model_metrics = None
        self.test_evaluation = None
        self.load_error = None

        resolved_model_path = Path(model_path) if model_path is not None else Path(MODEL_PATH)
        resolved_vectorizer_path = (
            Path(vectorizer_path) if vectorizer_path is not None else Path(VECTORIZER_PATH)
        )
        resolved_metrics_path = (
            Path(metrics_path) if metrics_path is not None else Path(METRICS_PATH)
        )
        resolved_test_metrics_path = (
            Path(test_metrics_path) if test_metrics_path is not None else Path(TEST_METRICS_PATH)
        )

        errors: list[str] = []

        self.model = self._load_joblib(resolved_model_path, "model", errors)
        self.vectorizer = self._load_joblib(resolved_vectorizer_path, "vectorizer", errors)
        self.model_metrics = self._load_json(resolved_metrics_path, "model_metrics", errors)
        self.test_evaluation = self._load_json(
            resolved_test_metrics_path, "test_evaluation", errors
        )

        if errors:
            self.load_error = "; ".join(errors)
            logger.error("Failed to load one or more artifacts: %s", self.load_error)
        else:
            logger.info("All sentiment analysis artifacts loaded successfully.")

    @staticmethod
    def _load_joblib(path: Path, name: str, errors: list[str]) -> Any | None:
        """Load a joblib artifact, appending any error to *errors*."""
        if not path.exists():
            errors.append(f"Missing {name} artifact at '{path}'")
            return None
        try:
            return joblib.load(path)
        except Exception as exc:
            errors.append(f"Corrupted or unreadable {name} artifact at '{path}': {exc}")
            return None

    @staticmethod
    def _load_json(path: Path, name: str, errors: list[str]) -> dict[str, Any] | None:
        """Load a JSON artifact, appending any error to *errors*."""
        if not path.exists():
            errors.append(f"Missing {name} file at '{path}'")
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                errors.append(f"Invalid {name} JSON structure at '{path}': expected object")
                return None
            return data
        except Exception as exc:
            errors.append(f"Corrupted or unreadable {name} JSON at '{path}': {exc}")
            return None

    def _ensure_ready(self) -> None:
        """Raise ModelNotLoadedError if required ML artifacts are unavailable."""
        if not self.is_ready:
            raise ModelNotLoadedError(
                self.load_error or "Model and vectorizer are not loaded."
            )

    def _format_prediction(
        self, original_review: str, pred_id: int, proba_row: Any
    ) -> dict[str, Any]:
        """Build a standardized prediction dictionary from raw model outputs."""
        classes = [int(c) for c in self.model.classes_]
        prob_by_id = {cls_id: float(p) for cls_id, p in zip(classes, proba_row)}
        prob_by_name = {
            ID_TO_LABEL[cls_id].lower(): round(prob, 6)
            for cls_id, prob in prob_by_id.items()
        }
        sentiment = ID_TO_LABEL[pred_id]
        confidence = round(prob_by_id.get(pred_id, float(max(proba_row))), 6)

        return {
            "review": original_review,
            "sentiment": sentiment,
            "sentiment_id": pred_id,
            "confidence": confidence,
            "probabilities": {
                "negative": prob_by_name.get("negative", 0.0),
                "neutral": prob_by_name.get("neutral", 0.0),
                "positive": prob_by_name.get("positive", 0.0),
            },
        }

    def predict_single(self, review: str) -> dict[str, Any]:
        """Clean and predict sentiment for a single review string."""
        self._ensure_ready()
        cleaned = clean_text(review)
        features = self.vectorizer.transform([cleaned])
        pred_id = int(self.model.predict(features)[0])
        proba_row = self.model.predict_proba(features)[0]
        return self._format_prediction(review, pred_id, proba_row)

    def predict_batch(self, reviews: list[str]) -> list[dict[str, Any]]:
        """Clean and predict sentiment for a list of review strings."""
        self._ensure_ready()
        cleaned_reviews = [clean_text(text) for text in reviews]
        features = self.vectorizer.transform(cleaned_reviews)
        pred_ids = self.model.predict(features)
        probas = self.model.predict_proba(features)

        return [
            self._format_prediction(original, int(pred_id), proba_row)
            for original, pred_id, proba_row in zip(reviews, pred_ids, probas)
        ]

    def predict_csv(self, file_bytes: bytes) -> pd.DataFrame:
        """Parse an uploaded CSV, predict sentiment for valid 'text' rows, and return a DataFrame.

        Preserves all original columns and rows. Empty or whitespace-only 'text' rows
        receive empty prediction fields without discarding valid rows.
        """
        self._ensure_ready()

        if not file_bytes or not file_bytes.strip():
            raise ValueError("Uploaded CSV file is empty.")

        try:
            decoded = file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"CSV file must be UTF-8 encoded: {exc}") from exc

        try:
            df = pd.read_csv(io.StringIO(decoded))
        except Exception as exc:
            raise ValueError(f"Malformed CSV file: {exc}") from exc

        if "text" not in df.columns:
            raise ValueError("CSV file must contain a column named 'text'.")

        if df.empty:
            raise ValueError("CSV file contains no data rows.")

        result = df.copy()

        # Identify non-empty rows without silently dropping any row from the output
        valid_indices: list[Any] = []
        valid_texts: list[str] = []
        for idx, raw_val in result["text"].items():
            if raw_val is None or (isinstance(raw_val, float) and pd.isna(raw_val)):
                continue
            text_str = str(raw_val)
            if not text_str.strip():
                continue
            valid_indices.append(idx)
            valid_texts.append(text_str)

        if not valid_texts:
            raise ValueError("CSV file contains no non-empty review text rows.")

        predictions = self.predict_batch(valid_texts)

        result["predicted_sentiment"] = pd.Series(dtype="object")
        result["sentiment_id"] = pd.Series(dtype="Int64")
        result["confidence"] = pd.Series(dtype="float64")
        result["prob_negative"] = pd.Series(dtype="float64")
        result["prob_neutral"] = pd.Series(dtype="float64")
        result["prob_positive"] = pd.Series(dtype="float64")

        for idx, pred in zip(valid_indices, predictions):
            result.at[idx, "predicted_sentiment"] = pred["sentiment"]
            result.at[idx, "sentiment_id"] = pred["sentiment_id"]
            result.at[idx, "confidence"] = pred["confidence"]
            result.at[idx, "prob_negative"] = pred["probabilities"]["negative"]
            result.at[idx, "prob_neutral"] = pred["probabilities"]["neutral"]
            result.at[idx, "prob_positive"] = pred["probabilities"]["positive"]

        return result

    def get_model_info(self) -> dict[str, Any]:
        """Return selected model metadata, validation metrics, and test metrics."""
        if not self.metrics_loaded:
            raise ModelNotLoadedError(
                self.load_error or "Model evaluation metrics are not loaded."
            )

        assert self.model_metrics is not None
        assert self.test_evaluation is not None

        selected = self.model_metrics.get("selected_model", {})
        model_name = (
            selected.get("model_family")
            or self.test_evaluation.get("model_family")
            or "Unknown"
        )

        return {
            "model_name": model_name,
            "selection_metric": self.model_metrics.get("selection_metric"),
            "supported_classes": list(SENTIMENT_LABELS),
            "label_mapping": dict(ID_TO_LABEL),
            "tfidf_config": selected.get("tfidf_config", {}),
            "model_params": selected.get("model_params", {}),
            "vocab_size": selected.get("vocab_size"),
            "validation_metrics": selected.get("val_metrics", {}),
            "test_metrics": self.test_evaluation.get("test_metrics", {}),
            "test_num_rows": self.test_evaluation.get("test_num_rows"),
        }

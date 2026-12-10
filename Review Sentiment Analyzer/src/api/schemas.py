"""Pydantic v2 request and response schemas for the Sentiment Analysis API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

MAX_REVIEW_LENGTH: int = 10_000
MAX_BATCH_SIZE: int = 1_000


def _validate_review_text(value: str) -> str:
    """Validate that a review string is non-empty after stripping and within length limits."""
    if not value.strip():
        raise ValueError("Review text must not be empty or whitespace-only.")
    if len(value) > MAX_REVIEW_LENGTH:
        raise ValueError(
            f"Review text exceeds maximum allowed length of {MAX_REVIEW_LENGTH} characters."
        )
    return value


class SentimentProbabilities(BaseModel):
    """Per-class probability distribution summing to ~1.0."""

    negative: float = Field(..., ge=0.0, le=1.0, description="Probability of Negative sentiment.")
    neutral: float = Field(..., ge=0.0, le=1.0, description="Probability of Neutral sentiment.")
    positive: float = Field(..., ge=0.0, le=1.0, description="Probability of Positive sentiment.")


class PredictRequest(BaseModel):
    """Request payload for single review sentiment prediction."""

    review: str = Field(
        ...,
        min_length=1,
        max_length=MAX_REVIEW_LENGTH,
        description="Customer review text to analyze.",
        examples=["The hotel room was spotless and the staff were very welcoming!"],
    )

    @field_validator("review")
    @classmethod
    def check_review_not_blank(cls, value: str) -> str:
        """Reject empty or whitespace-only reviews."""
        return _validate_review_text(value)


class PredictResponse(BaseModel):
    """Response payload for a single review sentiment prediction."""

    review: str = Field(..., description="Original review text.")
    sentiment: str = Field(..., description="Predicted sentiment label (Negative, Neutral, Positive).")
    sentiment_id: int = Field(..., ge=0, le=2, description="Numeric sentiment ID (0=Negative, 1=Neutral, 2=Positive).")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score for the predicted sentiment.")
    probabilities: SentimentProbabilities = Field(..., description="Class probability breakdown.")


class BatchPredictRequest(BaseModel):
    """Request payload for JSON batch sentiment prediction."""

    reviews: list[str] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        description="Non-empty list of customer review strings.",
        examples=[
            [
                "Amazing stay, loved the breakfast!",
                "It was okay, nothing special.",
                "Terrible service and dirty room.",
            ]
        ],
    )

    @field_validator("reviews")
    @classmethod
    def check_reviews_valid(cls, values: list[str]) -> list[str]:
        """Validate every review in the batch."""
        for idx, item in enumerate(values):
            try:
                _validate_review_text(item)
            except ValueError as exc:
                raise ValueError(f"Invalid review at index {idx}: {exc}") from exc
        return values


class BatchPredictResponse(BaseModel):
    """Response payload for JSON batch sentiment prediction."""

    total: int = Field(..., ge=1, description="Total number of reviews processed.")
    predictions: list[PredictResponse] = Field(..., description="Predictions in input order.")


class RootResponse(BaseModel):
    """Root application status response."""

    status: str = Field(..., description="Application running status.")
    project: str = Field(..., description="Project name.")
    version: str = Field(..., description="API version.")
    docs_url: str = Field(..., description="Swagger UI documentation path.")


class HealthResponse(BaseModel):
    """Health check response indicating artifact readiness."""

    status: str = Field(..., description="Service health status ('healthy' or 'unhealthy').")
    model_loaded: bool = Field(..., description="Whether the trained classifier is loaded.")
    vectorizer_loaded: bool = Field(..., description="Whether the TF-IDF vectorizer is loaded.")
    metrics_loaded: bool = Field(..., description="Whether model and test evaluation metrics are loaded.")
    error: str | None = Field(default=None, description="Artifact load error message, if any.")


class ModelInfoResponse(BaseModel):
    """Model metadata, configuration, and validation/test evaluation metrics."""

    model_name: str = Field(..., description="Selected model family name.")
    selection_metric: str | None = Field(default=None, description="Metric used to select the best model.")
    supported_classes: list[str] = Field(..., description="Supported sentiment class labels.")
    label_mapping: dict[int, str] = Field(..., description="Mapping from numeric sentiment ID to label.")
    tfidf_config: dict[str, Any] = Field(default_factory=dict, description="TF-IDF vectorizer configuration.")
    model_params: dict[str, Any] = Field(default_factory=dict, description="Trained model hyperparameters.")
    vocab_size: int | None = Field(default=None, description="Number of features in the TF-IDF vocabulary.")
    validation_metrics: dict[str, Any] = Field(default_factory=dict, description="Validation split evaluation metrics.")
    test_metrics: dict[str, Any] = Field(default_factory=dict, description="Held-out test split evaluation metrics.")
    test_num_rows: int | None = Field(default=None, description="Number of rows in the held-out test split.")

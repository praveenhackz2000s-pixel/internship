"""FastAPI application entry point for Customer Review Sentiment Analysis."""

from __future__ import annotations

import io
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    RootResponse,
)
from src.api.service import ModelNotLoadedError, SentimentService
from src.config import FRONTEND_DIR

APP_TITLE = "Customer Review Sentiment Analysis API"
APP_DESCRIPTION = (
    "REST API for classifying customer reviews into Negative, Neutral, or Positive "
    "sentiment using a trained TF-IDF + Logistic Regression model. Supports single "
    "review prediction (`/predict`), JSON batch prediction (`/predict-batch`), "
    "CSV file upload (`/predict-batch/csv`), health checks, and model evaluation metrics."
)
APP_VERSION = "1.0.0"

service = SentimentService()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load ML artifacts once at startup and attach service to app state."""
    service.load_artifacts()
    app.state.service = service
    yield


app = FastAPI(
    title=APP_TITLE,
    description=APP_DESCRIPTION,
    version=APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_model=RootResponse, tags=["General"])
def read_root() -> RootResponse:
    """Return basic application status, project name, and API version."""
    return RootResponse(
        status="ok",
        project=APP_TITLE,
        version=APP_VERSION,
        docs_url="/docs",
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": HealthResponse}},
    tags=["General"],
)
def health_check() -> HealthResponse | JSONResponse:
    """Verify whether the trained model and vectorizer loaded successfully."""
    payload = HealthResponse(
        status="healthy" if service.is_ready else "unhealthy",
        model_loaded=service.model is not None,
        vectorizer_loaded=service.vectorizer is not None,
        metrics_loaded=service.metrics_loaded,
        error=service.load_error,
    )
    if not service.is_ready:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(),
        )
    return payload


@app.post("/predict", response_model=PredictResponse, tags=["Predictions"])
def predict_single(request: PredictRequest) -> PredictResponse:
    """Predict sentiment for a single customer review."""
    try:
        result = service.predict_single(request.review)
        return PredictResponse(**result)
    except ModelNotLoadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@app.post("/predict-batch", response_model=BatchPredictResponse, tags=["Predictions"])
def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    """Predict sentiment for a JSON batch of customer reviews.

    For CSV file uploads, use `POST /predict-batch/csv` with a multipart file
    containing a `text` column.
    """
    try:
        predictions = service.predict_batch(request.reviews)
        return BatchPredictResponse(
            total=len(predictions),
            predictions=[PredictResponse(**item) for item in predictions],
        )
    except ModelNotLoadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@app.post("/predict-batch/csv", tags=["Predictions"])
async def predict_batch_csv(file: UploadFile = File(...)) -> StreamingResponse:
    """Predict sentiment for an uploaded CSV file containing a `text` column.

    Preserves all original columns and returns a downloadable CSV with added
    `predicted_sentiment`, `sentiment_id`, `confidence`, `prob_negative`,
    `prob_neutral`, and `prob_positive` columns.
    """
    try:
        content = await file.read()
        result_df = service.predict_csv(content)
    except ModelNotLoadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    csv_buffer = io.StringIO()
    result_df.to_csv(csv_buffer, index=False)
    csv_buffer.seek(0)

    return StreamingResponse(
        iter([csv_buffer.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": 'attachment; filename="sentiment_predictions.csv"'
        },
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Model"])
def get_model_info() -> ModelInfoResponse:
    """Return selected model details, validation metrics, and final test metrics."""
    try:
        info = service.get_model_info()
        return ModelInfoResponse(**info)
    except ModelNotLoadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


if FRONTEND_DIR.exists():
    app.mount("/app", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

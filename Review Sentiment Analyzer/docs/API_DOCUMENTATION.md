# API Documentation

Base URL (local development): `http://127.0.0.1:8000`  
Interactive Swagger UI: `http://127.0.0.1:8000/docs`

---

## 1. `GET /`

Returns application status, project name, version, and Swagger docs URL.

**Response (`200 OK`)**:
```json
{
  "status": "ok",
  "project": "Customer Review Sentiment Analysis API",
  "version": "1.0.0",
  "docs_url": "/docs"
}
```

---

## 2. `GET /health`

Checks whether the ML model, TF-IDF vectorizer, and evaluation metrics loaded at startup.

**Response (`200 OK`)**:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "vectorizer_loaded": true,
  "metrics_loaded": true,
  "error": null
}
```
Returns `503 Service Unavailable` with `"status": "unhealthy"` and error details if required artifacts are missing or corrupted.

---

## 3. `POST /predict`

Predicts sentiment for a single customer review.

**Request Body**:
```json
{
  "review": "The product arrived quickly and works amazingly well!"
}
```
Validation rules:
- `review` is required, non-empty after whitespace stripping, and at most `10,000` characters.
- Invalid/empty inputs return `422 Unprocessable Entity`.

**Response (`200 OK`)**:
```json
{
  "review": "The product arrived quickly and works amazingly well!",
  "sentiment": "Positive",
  "sentiment_id": 2,
  "confidence": 0.513472,
  "probabilities": {
    "negative": 0.220556,
    "neutral": 0.265972,
    "positive": 0.513472
  }
}
```
*(Values are actual model `predict_proba()` estimates, not guarantees of correctness.)*

---

## 4. `POST /predict-batch`

Predicts sentiment for a JSON list of reviews (`1` to `1,000` items).

**Request Body**:
```json
{
  "reviews": [
    "Great stay!",
    "Awful room."
  ]
}
```

**Response (`200 OK`)**:
```json
{
  "total": 2,
  "predictions": [
    {
      "review": "Great stay!",
      "sentiment": "Positive",
      "sentiment_id": 2,
      "confidence": 0.671234,
      "probabilities": {
        "negative": 0.142100,
        "neutral": 0.186666,
        "positive": 0.671234
      }
    },
    {
      "review": "Awful room.",
      "sentiment": "Negative",
      "sentiment_id": 0,
      "confidence": 0.520000,
      "probabilities": {
        "negative": 0.520000,
        "neutral": 0.180000,
        "positive": 0.300000
      }
    }
  ]
}
```

---

## 5. `POST /predict-batch/csv`

Accepts a `multipart/form-data` CSV file upload (`file`) containing a column named `text`.

- Preserves all original CSV columns and rows.
- Appends `predicted_sentiment`, `sentiment_id`, `confidence`, `prob_negative`, `prob_neutral`, and `prob_positive`.
- Returns `200 OK` with `Content-Type: text/csv` and `Content-Disposition: attachment; filename="sentiment_predictions.csv"`.
- Returns `400 Bad Request` for empty files, non-UTF-8 encoding, malformed CSVs, missing `text` column, or CSVs with no non-empty review rows.

---

## 6. `GET /model-info`

Returns the selected model name, TF-IDF configuration, model parameters, vocabulary size, supported sentiment classes, validation metrics, and held-out test metrics (`94` rows). Returns `503 Service Unavailable` if metrics files are missing.

"""API integration tests for the FastAPI Sentiment Analysis backend."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import service as service_module
from src.api.main import APP_TITLE, APP_VERSION, app


@pytest.fixture
def client() -> TestClient:
    """Provide a TestClient with lifespan startup/shutdown executed."""
    with TestClient(app) as test_client:
        yield test_client


def test_root_endpoint(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["project"] == APP_TITLE
    assert data["version"] == APP_VERSION
    assert data["docs_url"] == "/docs"


def test_health_endpoint_healthy(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["vectorizer_loaded"] is True
    assert data["metrics_loaded"] is True
    assert data["error"] is None


def test_health_and_predict_return_503_when_artifacts_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing_model = tmp_path / "missing_model.joblib"
    missing_vec = tmp_path / "missing_vectorizer.joblib"
    missing_metrics = tmp_path / "missing_metrics.json"
    missing_test_metrics = tmp_path / "missing_test_metrics.json"

    monkeypatch.setattr(service_module, "MODEL_PATH", missing_model)
    monkeypatch.setattr(service_module, "VECTORIZER_PATH", missing_vec)
    monkeypatch.setattr(service_module, "METRICS_PATH", missing_metrics)
    monkeypatch.setattr(service_module, "TEST_METRICS_PATH", missing_test_metrics)

    with TestClient(app) as broken_client:
        health_resp = broken_client.get("/health")
        assert health_resp.status_code == 503
        health_data = health_resp.json()
        assert health_data["status"] == "unhealthy"
        assert health_data["model_loaded"] is False
        assert health_data["vectorizer_loaded"] is False
        assert health_data["metrics_loaded"] is False
        assert health_data["error"] is not None

        predict_resp = broken_client.post("/predict", json={"review": "Great product!"})
        assert predict_resp.status_code == 503

        batch_resp = broken_client.post(
            "/predict-batch", json={"reviews": ["Great product!"]}
        )
        assert batch_resp.status_code == 503

        info_resp = broken_client.get("/model-info")
        assert info_resp.status_code == 503


@pytest.mark.parametrize(
    ("review_text", "expected_sentiment", "expected_id"),
    [
        (
            "Parking is on the main heavy road Somebody can hit your car It is not save ",
            "Negative",
            0,
        ),
        (
            "Solid property close to Pera Large comfortable room It is on a busy road so when you walk out its a bit busy but the good part is that easy to get a taxi and the Pera / Gelata Tower area is very close walk They have a solid pool sauna area in the basement ",
            "Neutral",
            1,
        ),
        (
            "Pera Palace is an iconic and prestigious hotel in Istanbul a stay with history and a memory to be carried out for life time!",
            "Positive",
            2,
        ),
    ],
)
def test_predict_single_sentiments_and_probabilities(
    client: TestClient,
    review_text: str,
    expected_sentiment: str,
    expected_id: int,
) -> None:
    response = client.post("/predict", json={"review": review_text})
    assert response.status_code == 200
    data = response.json()

    assert data["review"] == review_text
    assert data["sentiment"] == expected_sentiment
    assert data["sentiment_id"] == expected_id
    assert 0.0 <= data["confidence"] <= 1.0

    probs = data["probabilities"]
    assert set(probs.keys()) == {"negative", "neutral", "positive"}
    for prob in probs.values():
        assert 0.0 <= prob <= 1.0
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-4)


def test_predict_validation_errors(client: TestClient) -> None:
    # Empty string
    resp_empty = client.post("/predict", json={"review": ""})
    assert resp_empty.status_code == 422

    # Whitespace-only
    resp_ws = client.post("/predict", json={"review": "   \t\n  "})
    assert resp_ws.status_code == 422

    # Missing field
    resp_missing = client.post("/predict", json={})
    assert resp_missing.status_code == 422

    # Excessively long input (> 10,000 chars)
    resp_long = client.post("/predict", json={"review": "a" * 10_001})
    assert resp_long.status_code == 422

    # Invalid JSON body
    resp_invalid_json = client.post(
        "/predict",
        content=b"{invalid json",
        headers={"Content-Type": "application/json"},
    )
    assert resp_invalid_json.status_code == 422


def test_predict_batch_valid_and_empty_rejection(client: TestClient) -> None:
    reviews = [
        "Horrible quality, broke immediately.",
        "Decent enough for the price, nothing extraordinary.",
        "Loved it! Exceeded my expectations in every way.",
    ]
    response = client.post("/predict-batch", json={"reviews": reviews})
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == len(reviews)
    assert len(data["predictions"]) == len(reviews)

    for original, pred in zip(reviews, data["predictions"]):
        assert pred["review"] == original
        assert pred["sentiment"] in {"Negative", "Neutral", "Positive"}
        assert pred["sentiment_id"] in {0, 1, 2}
        assert sum(pred["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)

    # Empty batch rejection
    empty_resp = client.post("/predict-batch", json={"reviews": []})
    assert empty_resp.status_code == 422

    # Batch containing whitespace-only review
    invalid_item_resp = client.post(
        "/predict-batch", json={"reviews": ["Good product", "   "]}
    )
    assert invalid_item_resp.status_code == 422


def test_predict_batch_csv_valid(client: TestClient) -> None:
    csv_content = (
        "id,text,source\n"
        '1,"Pera Palace is an iconic and prestigious hotel in Istanbul a stay with history and a memory to be carried out for life time!",web\n'
        '2,"   ",mobile\n'
        '3,"Parking is on the main heavy road Somebody can hit your car It is not save ",web\n'
    ).encode("utf-8")

    response = client.post(
        "/predict-batch/csv",
        files={"file": ("reviews.csv", csv_content, "text/csv")},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert "attachment" in response.headers.get("content-disposition", "")

    result_df = pd.read_csv(io.StringIO(response.text))
    assert len(result_df) == 3
    for col in (
        "id",
        "text",
        "source",
        "predicted_sentiment",
        "sentiment_id",
        "confidence",
        "prob_negative",
        "prob_neutral",
        "prob_positive",
    ):
        assert col in result_df.columns

    # Valid rows have predictions; whitespace row is preserved with NaN predictions
    assert result_df.loc[0, "predicted_sentiment"] == "Positive"
    assert pd.isna(result_df.loc[1, "predicted_sentiment"])
    assert result_df.loc[2, "predicted_sentiment"] == "Negative"

    for row_idx in (0, 2):
        prob_sum = (
            result_df.loc[row_idx, "prob_negative"]
            + result_df.loc[row_idx, "prob_neutral"]
            + result_df.loc[row_idx, "prob_positive"]
        )
        assert prob_sum == pytest.approx(1.0, abs=1e-4)


def test_predict_batch_csv_errors(client: TestClient) -> None:
    # Missing 'text' column
    missing_col_csv = b"id,review\n1,Great product!\n"
    resp_missing = client.post(
        "/predict-batch/csv",
        files={"file": ("missing.csv", missing_col_csv, "text/csv")},
    )
    assert resp_missing.status_code == 400
    assert "text" in resp_missing.json()["detail"].lower()

    # Malformed CSV (unclosed quote / parser error)
    malformed_csv = b'text\n"unclosed quote\n1,2,3\n'
    resp_malformed = client.post(
        "/predict-batch/csv",
        files={"file": ("malformed.csv", malformed_csv, "text/csv")},
    )
    assert resp_malformed.status_code == 400

    # Non-UTF-8 binary payload
    invalid_utf8 = b"\xff\xfe\x00\x00"
    resp_utf8 = client.post(
        "/predict-batch/csv",
        files={"file": ("binary.csv", invalid_utf8, "text/csv")},
    )
    assert resp_utf8.status_code == 400


def test_model_info_endpoint(client: TestClient) -> None:
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()

    assert isinstance(data["model_name"], str) and len(data["model_name"]) > 0
    assert data["supported_classes"] == ["Negative", "Neutral", "Positive"]
    assert data["label_mapping"] == {"0": "Negative", "1": "Neutral", "2": "Positive"}
    assert isinstance(data["validation_metrics"], dict) and len(data["validation_metrics"]) > 0
    assert isinstance(data["test_metrics"], dict) and len(data["test_metrics"]) > 0
    assert isinstance(data["vocab_size"], int) and data["vocab_size"] > 0


def test_swagger_docs_endpoint(client: TestClient) -> None:
    response = client.get("/docs")
    assert response.status_code == 200
    assert "swagger" in response.text.lower()

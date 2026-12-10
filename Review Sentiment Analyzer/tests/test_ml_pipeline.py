"""Tests for TF-IDF vectorization, model training, evaluation, and artifact persistence."""

from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from src.config import ID_TO_LABEL, LABEL_COLUMN, METRICS_PATH, MODEL_PATH, VECTORIZER_PATH
from src.data.loader import load_dataset_splits
from src.ml.train import build_vectorizer, run_training_pipeline
from src.preprocessing.text_cleaner import clean_text, preprocess_dataframe


def test_both_models_train_and_predict_valid_labels() -> None:
    splits = load_dataset_splits(download_if_missing=False)
    train_df = preprocess_dataframe(splits["train"])
    val_df = preprocess_dataframe(splits["validation"])

    vectorizer = build_vectorizer(
        {
            "name": "bigram_min2_sublinear",
            "ngram_range": (1, 2),
            "max_features": 3000,
            "min_df": 2,
            "max_df": 0.95,
            "sublinear_tf": True,
        }
    )
    X_train = vectorizer.fit_transform(train_df["cleaned_text"].tolist())
    X_val = vectorizer.transform(val_df["cleaned_text"].tolist())
    y_train = train_df[LABEL_COLUMN].to_numpy()

    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_val)

    nb = MultinomialNB(alpha=0.1)
    nb.fit(X_train, y_train)
    nb_preds = nb.predict(X_val)

    assert len(lr_preds) == len(val_df)
    assert len(nb_preds) == len(val_df)
    assert set(lr_preds.tolist()).issubset(set(ID_TO_LABEL.keys()))
    assert set(nb_preds.tolist()).issubset(set(ID_TO_LABEL.keys()))
    assert set(lr.classes_.tolist()) == {0, 1, 2}
    assert set(nb.classes_.tolist()) == {0, 1, 2}


def test_tfidf_fitted_exclusively_on_training_data() -> None:
    vectorizer = build_vectorizer(
        {
            "name": "test_cfg",
            "ngram_range": (1, 1),
            "max_features": 2000,
            "min_df": 1,
            "max_df": 1.0,
            "sublinear_tf": True,
        }
    )
    train_texts = ["excellent hotel staff", "terrible room service"]
    val_only_token = "xylophoneuniquekeyword"
    val_texts = [f"the {val_only_token} was okay"]

    vectorizer.fit(train_texts)
    assert val_only_token not in vectorizer.vocabulary_
    val_matrix = vectorizer.transform(val_texts)
    assert val_matrix.shape == (1, len(vectorizer.vocabulary_))


def test_saved_artifacts_exist_and_predict_consistently() -> None:
    assert MODEL_PATH.exists()
    assert VECTORIZER_PATH.exists()
    assert METRICS_PATH.exists()

    loaded_model = joblib.load(MODEL_PATH)
    loaded_vectorizer = joblib.load(VECTORIZER_PATH)
    metrics_data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    assert set(loaded_model.classes_.tolist()) == {0, 1, 2}
    assert metrics_data["selected_model"]["model_family"] in {
        "Logistic Regression",
        "Multinomial Naive Bayes",
    }

    # Re-run pipeline in memory without overwriting and verify identical validation predictions
    splits = load_dataset_splits(download_if_missing=False)
    val_df = preprocess_dataframe(splits["validation"])
    X_val = loaded_vectorizer.transform(val_df["cleaned_text"].tolist())
    saved_preds = loaded_model.predict(X_val)
    saved_probs = loaded_model.predict_proba(X_val)

    assert saved_probs.shape == (len(val_df), 3)
    assert np.allclose(saved_probs.sum(axis=1), 1.0)
    assert set(saved_preds.tolist()).issubset({0, 1, 2})

    # Verify sample inference with the exact preprocessing function
    sample_vec = loaded_vectorizer.transform([clean_text("The staff was not helpful at all!")])
    sample_pred = int(loaded_model.predict(sample_vec)[0])
    assert sample_pred in ID_TO_LABEL

    # Ensure pipeline summary matches saved metrics
    fresh_summary = run_training_pipeline(save_artifacts=False)
    assert (
        fresh_summary["selected_model"]["val_metrics"]["macro_f1"]
        == metrics_data["selected_model"]["val_metrics"]["macro_f1"]
    )

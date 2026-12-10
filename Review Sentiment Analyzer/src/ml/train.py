"""Training, validation comparison, selection, and persistence for sentiment models.

Strictly fits TF-IDF and classifiers on the training split (trainFull.csv) and
evaluates on the validation split (valFull.csv). The test split (testFull.csv)
is never used during training or model selection.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from src.config import (
    ARTIFACTS_DIR,
    LABEL_COLUMN,
    METRICS_PATH,
    MODEL_PATH,
    PLOTS_DIR,
    RANDOM_SEED,
    VECTORIZER_PATH,
)
from src.data.loader import load_dataset_splits
from src.ml.evaluate import (
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_model_comparison,
)
from src.preprocessing.text_cleaner import preprocess_dataframe

TFIDF_CONFIGS: list[dict[str, Any]] = [
    {
        "name": "unigram_min2_sublinear",
        "ngram_range": (1, 1),
        "max_features": 2000,
        "min_df": 2,
        "max_df": 0.95,
        "sublinear_tf": True,
    },
    {
        "name": "bigram_min2_sublinear",
        "ngram_range": (1, 2),
        "max_features": 3000,
        "min_df": 2,
        "max_df": 0.95,
        "sublinear_tf": True,
    },
    {
        "name": "bigram_min1_sublinear",
        "ngram_range": (1, 2),
        "max_features": 5000,
        "min_df": 1,
        "max_df": 0.95,
        "sublinear_tf": True,
    },
]

LR_PARAM_GRID: list[dict[str, Any]] = [
    {"C": c_val, "class_weight": cw, "max_iter": 1000, "random_state": RANDOM_SEED}
    for cw in ("balanced", None)
    for c_val in (0.5, 1.0, 2.0, 5.0)
]

NB_PARAM_GRID: list[dict[str, Any]] = [
    {"alpha": alpha} for alpha in (0.1, 0.25, 0.5, 1.0)
]


@dataclass
class ExperimentResult:
    model_family: str
    tfidf_config: dict[str, Any]
    model_params: dict[str, Any]
    val_metrics: dict[str, Any]
    vectorizer: TfidfVectorizer
    model: Any

    @property
    def selection_key(self) -> tuple[float, float, float]:
        return (
            self.val_metrics["macro_f1"],
            self.val_metrics["weighted_f1"],
            self.val_metrics["accuracy"],
        )

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "model_family": self.model_family,
            "tfidf_config": {
                k: list(v) if isinstance(v, tuple) else v
                for k, v in self.tfidf_config.items()
            },
            "model_params": self.model_params,
            "val_metrics": self.val_metrics,
        }


def build_vectorizer(config: dict[str, Any]) -> TfidfVectorizer:
    """Create a TfidfVectorizer from a configuration dict (excluding 'name')."""
    params = {k: v for k, v in config.items() if k != "name"}
    return TfidfVectorizer(**params)


def run_training_pipeline(save_artifacts: bool = True) -> dict[str, Any]:
    """Train and compare Logistic Regression and Multinomial Naive Bayes on validation data."""
    splits = load_dataset_splits(download_if_missing=False)

    # Preprocess train and validation splits independently (test split untouched)
    train_df = preprocess_dataframe(splits["train"])
    val_df = preprocess_dataframe(splits["validation"])

    X_train_text = train_df["cleaned_text"].tolist()
    y_train: np.ndarray = train_df[LABEL_COLUMN].to_numpy()
    X_val_text = val_df["cleaned_text"].tolist()
    y_val: np.ndarray = val_df[LABEL_COLUMN].to_numpy()

    lr_results: list[ExperimentResult] = []
    nb_results: list[ExperimentResult] = []

    for tfidf_cfg in TFIDF_CONFIGS:
        # Fit TF-IDF exclusively on training data
        vectorizer = build_vectorizer(tfidf_cfg)
        X_train_vec = vectorizer.fit_transform(X_train_text)
        X_val_vec = vectorizer.transform(X_val_text)

        for lr_params in LR_PARAM_GRID:
            clf = LogisticRegression(**lr_params)
            clf.fit(X_train_vec, y_train)
            val_preds = clf.predict(X_val_vec)
            metrics = compute_classification_metrics(y_val, val_preds)
            lr_results.append(
                ExperimentResult(
                    model_family="Logistic Regression",
                    tfidf_config=tfidf_cfg,
                    model_params=lr_params,
                    val_metrics=metrics,
                    vectorizer=vectorizer,
                    model=clf,
                )
            )

        for nb_params in NB_PARAM_GRID:
            clf = MultinomialNB(**nb_params)
            clf.fit(X_train_vec, y_train)
            val_preds = clf.predict(X_val_vec)
            metrics = compute_classification_metrics(y_val, val_preds)
            nb_results.append(
                ExperimentResult(
                    model_family="Multinomial Naive Bayes",
                    tfidf_config=tfidf_cfg,
                    model_params=nb_params,
                    val_metrics=metrics,
                    vectorizer=vectorizer,
                    model=clf,
                )
            )

    best_lr = max(lr_results, key=lambda r: r.selection_key)
    best_nb = max(nb_results, key=lambda r: r.selection_key)
    best_overall = max([best_lr, best_nb], key=lambda r: r.selection_key)

    summary: dict[str, Any] = {
        "selection_metric": "validation_macro_f1",
        "selected_model": {
            "model_family": best_overall.model_family,
            "tfidf_config": {
                k: list(v) if isinstance(v, tuple) else v
                for k, v in best_overall.tfidf_config.items()
            },
            "model_params": best_overall.model_params,
            "vocab_size": int(len(best_overall.vectorizer.vocabulary_)),
            "val_metrics": best_overall.val_metrics,
        },
        "best_per_family": {
            "logistic_regression": best_lr.to_summary_dict(),
            "multinomial_naive_bayes": best_nb.to_summary_dict(),
        },
        "experiments": {
            "logistic_regression": [r.to_summary_dict() for r in lr_results],
            "multinomial_naive_bayes": [r.to_summary_dict() for r in nb_results],
        },
    }

    if save_artifacts:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)

        joblib.dump(best_overall.model, MODEL_PATH)
        joblib.dump(best_overall.vectorizer, VECTORIZER_PATH)

        plot_confusion_matrix(
            best_lr.val_metrics["confusion_matrix"],
            "Logistic Regression — Validation Confusion Matrix",
            PLOTS_DIR / "cm_logistic_regression_val.png",
        )
        plot_confusion_matrix(
            best_nb.val_metrics["confusion_matrix"],
            "Multinomial Naive Bayes — Validation Confusion Matrix",
            PLOTS_DIR / "cm_multinomial_nb_val.png",
        )
        plot_model_comparison(
            best_lr.val_metrics,
            best_nb.val_metrics,
            PLOTS_DIR / "model_comparison_val.png",
        )

        METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    """Execute the training and validation comparison pipeline."""
    summary = run_training_pipeline(save_artifacts=True)
    lr = summary["best_per_family"]["logistic_regression"]
    nb = summary["best_per_family"]["multinomial_naive_bayes"]
    sel = summary["selected_model"]

    print("=== Best Logistic Regression (Validation) ===")
    print("TF-IDF:", lr["tfidf_config"])
    print("Params:", lr["model_params"])
    print("Metrics:", {k: lr["val_metrics"][k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")})
    print("Per-class:", lr["val_metrics"]["per_class"])
    print("Confusion Matrix:", lr["val_metrics"]["confusion_matrix"])

    print("\n=== Best Multinomial Naive Bayes (Validation) ===")
    print("TF-IDF:", nb["tfidf_config"])
    print("Params:", nb["model_params"])
    print("Metrics:", {k: nb["val_metrics"][k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")})
    print("Per-class:", nb["val_metrics"]["per_class"])
    print("Confusion Matrix:", nb["val_metrics"]["confusion_matrix"])

    print("\n=== Selected Model ===")
    print(f"Winner: {sel['model_family']} (Validation Macro F1 = {sel['val_metrics']['macro_f1']})")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved vectorizer: {VECTORIZER_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()

"""Final held-out test evaluation and error analysis for the selected model.

Evaluates the saved best model and TF-IDF vectorizer on testFull.csv (94 rows)
without retraining, tuning, or modifying the model or dataset.
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    ID_TO_LABEL,
    LABEL_COLUMN,
    METRICS_PATH,
    MODEL_PATH,
    PLOTS_DIR,
    SENTIMENT_LABELS,
    TEST_METRICS_PATH,
    TEXT_COLUMN,
    VECTORIZER_PATH,
)
from src.data.loader import load_dataset_splits
from src.ml.evaluate import compute_classification_metrics, plot_confusion_matrix
from src.preprocessing.text_cleaner import preprocess_dataframe


def _distribution_counts(labels: np.ndarray | list[int]) -> dict[str, int]:
    """Count occurrences for each sentiment class name."""
    counts = {name: 0 for name in SENTIMENT_LABELS}
    for label_id in labels:
        counts[ID_TO_LABEL[int(label_id)]] += 1
    return counts


def run_final_test_evaluation(save_artifacts: bool = True) -> dict[str, Any]:
    """Load saved model/vectorizer and evaluate on the held-out test split."""
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    val_summary = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    splits = load_dataset_splits(download_if_missing=False)
    test_df = preprocess_dataframe(splits["test"])

    X_test = vectorizer.transform(test_df["cleaned_text"].tolist())
    y_test: np.ndarray = test_df[LABEL_COLUMN].to_numpy()
    y_pred: np.ndarray = model.predict(X_test)
    y_proba: np.ndarray = model.predict_proba(X_test)

    test_metrics = compute_classification_metrics(y_test, y_pred)

    actual_dist = _distribution_counts(y_test)
    predicted_dist = _distribution_counts(y_pred)

    # Validation vs. Test comparison
    val_metrics = val_summary["selected_model"]["val_metrics"]
    val_vs_test = {
        "validation_accuracy": val_metrics["accuracy"],
        "test_accuracy": test_metrics["accuracy"],
        "validation_macro_f1": val_metrics["macro_f1"],
        "test_macro_f1": test_metrics["macro_f1"],
        "validation_weighted_f1": val_metrics["weighted_f1"],
        "test_weighted_f1": test_metrics["weighted_f1"],
        "per_class_f1": {
            lbl: {
                "validation": val_metrics["per_class"][lbl]["f1_score"],
                "test": test_metrics["per_class"][lbl]["f1_score"],
            }
            for lbl in SENTIMENT_LABELS
        },
    }

    # Misclassification error analysis
    misclassifications: list[dict[str, Any]] = []
    class_order = [ID_TO_LABEL[int(c)] for c in model.classes_]
    for idx in range(len(test_df)):
        actual_id = int(y_test[idx])
        pred_id = int(y_pred[idx])
        if actual_id != pred_id:
            probs = {
                class_order[c_idx]: round(float(y_proba[idx, c_idx]), 4)
                for c_idx in range(len(class_order))
            }
            misclassifications.append(
                {
                    "test_row_index": idx,
                    "original_review": str(test_df.iloc[idx][TEXT_COLUMN]),
                    "actual_sentiment": ID_TO_LABEL[actual_id],
                    "predicted_sentiment": ID_TO_LABEL[pred_id],
                    "probabilities": probs,
                }
            )

    results: dict[str, Any] = {
        "model_family": val_summary["selected_model"]["model_family"],
        "test_num_rows": int(len(test_df)),
        "test_metrics": test_metrics,
        "actual_distribution": actual_dist,
        "predicted_distribution": predicted_dist,
        "validation_vs_test": val_vs_test,
        "total_misclassifications": len(misclassifications),
        "misclassifications": misclassifications,
    }

    if save_artifacts:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)

        TEST_METRICS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
        plot_confusion_matrix(
            test_metrics["confusion_matrix"],
            f"{results['model_family']} — Held-Out Test Confusion Matrix (n={len(test_df)})",
            PLOTS_DIR / "cm_best_model_test.png",
        )
        (ARTIFACTS_DIR / "test_classification_report.txt").write_text(
            test_metrics["classification_report"],
            encoding="utf-8",
        )
        pd.DataFrame(
            [
                {
                    "test_row_index": m["test_row_index"],
                    "actual_sentiment": m["actual_sentiment"],
                    "predicted_sentiment": m["predicted_sentiment"],
                    "prob_negative": m["probabilities"].get("Negative"),
                    "prob_neutral": m["probabilities"].get("Neutral"),
                    "prob_positive": m["probabilities"].get("Positive"),
                    "original_review": m["original_review"],
                }
                for m in misclassifications
            ]
        ).to_csv(ARTIFACTS_DIR / "test_misclassifications.csv", index=False)

    return results


def main() -> None:
    """Run final test evaluation and print summary."""
    res = run_final_test_evaluation(save_artifacts=True)
    tm = res["test_metrics"]
    print(f"=== Final Held-Out Test Evaluation ({res['model_family']}, n={res['test_num_rows']}) ===")
    print(
        "Metrics:",
        {
            k: tm[k]
            for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")
        },
    )
    print("Per-class:", tm["per_class"])
    print("Confusion Matrix:", tm["confusion_matrix"])
    print("Actual distribution:", res["actual_distribution"])
    print("Predicted distribution:", res["predicted_distribution"])
    print("Validation vs Test:", res["validation_vs_test"])
    print(f"Total misclassifications: {res['total_misclassifications']} / {res['test_num_rows']}")
    print("\nMisclassified reviews:")
    for m in res["misclassifications"]:
        print(
            f"  [row {m['test_row_index']}] Actual={m['actual_sentiment']} -> Pred={m['predicted_sentiment']} | "
            f"probs={m['probabilities']} | text={m['original_review'][:140]!r}"
        )


if __name__ == "__main__":
    main()

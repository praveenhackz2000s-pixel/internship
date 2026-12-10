"""Tests for held-out test evaluation, reproducibility, and saved artifacts."""

from __future__ import annotations

import json

from src.config import ARTIFACTS_DIR, PLOTS_DIR, TEST_METRICS_PATH
from src.ml.final_eval import run_final_test_evaluation


def test_final_evaluation_artifacts_and_metrics_exist() -> None:
    assert TEST_METRICS_PATH.exists()
    assert (PLOTS_DIR / "cm_best_model_test.png").exists()
    assert (ARTIFACTS_DIR / "test_classification_report.txt").exists()
    assert (ARTIFACTS_DIR / "test_misclassifications.csv").exists()

    saved = json.loads(TEST_METRICS_PATH.read_text(encoding="utf-8"))
    assert saved["test_num_rows"] == 94
    assert saved["model_family"] == "Logistic Regression"
    assert sum(saved["actual_distribution"].values()) == 94
    assert sum(saved["predicted_distribution"].values()) == 94


def test_final_evaluation_is_reproducible() -> None:
    run1 = run_final_test_evaluation(save_artifacts=False)
    run2 = run_final_test_evaluation(save_artifacts=False)
    saved = json.loads(TEST_METRICS_PATH.read_text(encoding="utf-8"))

    assert run1["test_metrics"]["accuracy"] == run2["test_metrics"]["accuracy"]
    assert run1["test_metrics"]["macro_f1"] == run2["test_metrics"]["macro_f1"]
    assert run1["test_metrics"]["confusion_matrix"] == saved["test_metrics"]["confusion_matrix"]
    assert run1["total_misclassifications"] == saved["total_misclassifications"]

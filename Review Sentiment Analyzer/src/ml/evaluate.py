"""Model evaluation utilities and visualization helpers."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import ID_TO_LABEL, SENTIMENT_LABELS

LABEL_IDS: list[int] = sorted(ID_TO_LABEL.keys())


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
) -> dict[str, Any]:
    """Compute overall and per-class classification metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    p_per = precision_score(y_true, y_pred, labels=LABEL_IDS, average=None, zero_division=0)
    r_per = recall_score(y_true, y_pred, labels=LABEL_IDS, average=None, zero_division=0)
    f1_per = f1_score(y_true, y_pred, labels=LABEL_IDS, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_IDS)
    supports = cm.sum(axis=1)

    per_class: dict[str, dict[str, float | int]] = {}
    for idx, label_id in enumerate(LABEL_IDS):
        label_name = ID_TO_LABEL[label_id]
        per_class[label_name] = {
            "precision": round(float(p_per[idx]), 4),
            "recall": round(float(r_per[idx]), 4),
            "f1_score": round(float(f1_per[idx]), 4),
            "support": int(supports[idx]),
        }

    report_text = classification_report(
        y_true,
        y_pred,
        labels=LABEL_IDS,
        target_names=SENTIMENT_LABELS,
        zero_division=0,
    )

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_text,
    }


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    title: str,
    output_path: Path,
) -> Path:
    """Save a heatmap confusion matrix plot to *output_path*."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        np.asarray(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=SENTIMENT_LABELS,
        yticklabels=SENTIMENT_LABELS,
        cbar=False,
        ax=ax,
    )
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted Sentiment")
    ax.set_ylabel("True Sentiment")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_model_comparison(
    lr_metrics: dict[str, Any],
    nb_metrics: dict[str, Any],
    output_path: Path,
) -> Path:
    """Save a grouped bar chart comparing Logistic Regression and Naive Bayes on validation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metric_keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    metric_labels = ["Accuracy", "Macro\nPrecision", "Macro\nRecall", "Macro\nF1", "Weighted\nF1"]

    lr_vals = [lr_metrics[k] for k in metric_keys]
    nb_vals = [nb_metrics[k] for k in metric_keys]

    x = np.arange(len(metric_keys))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars1 = ax.bar(x - width / 2, lr_vals, width, label="Logistic Regression", color="#2563eb")
    bars2 = ax.bar(x + width / 2, nb_vals, width, label="Multinomial Naive Bayes", color="#0d9488")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("Score")
    ax.set_title("Validation Performance: Logistic Regression vs. Multinomial Naive Bayes", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path

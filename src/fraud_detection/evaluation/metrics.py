"""Validation metrics and threshold selection for binary fraud scores."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


class MetricInputError(ValueError):
    """Raised when labels or model scores cannot support binary evaluation."""


def _validated_labels_and_scores(
    labels: Any, scores: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and return one-dimensional binary labels and finite scores."""
    validated_labels = np.asarray(labels).reshape(-1)
    validated_scores = np.asarray(scores, dtype=float).reshape(-1)

    if validated_labels.size == 0:
        raise MetricInputError("Cannot evaluate an empty set of labels.")
    if validated_labels.shape != validated_scores.shape:
        raise MetricInputError("Labels and scores must have identical lengths.")
    if not np.isfinite(validated_scores).all():
        raise MetricInputError("Scores must be finite.")
    if not np.isin(validated_labels, [0, 1]).all():
        raise MetricInputError("Labels must contain only binary values 0 and 1.")
    if np.unique(validated_labels).size != 2:
        raise MetricInputError("Both classes must be present for ranking metrics.")
    return validated_labels.astype(int), validated_scores


def threshold_metrics(labels: Any, scores: Any, threshold: float) -> dict[str, float | int]:
    """Calculate operational classification metrics at one inclusive threshold."""
    validated_labels, validated_scores = _validated_labels_and_scores(labels, scores)
    if not np.isfinite(threshold):
        raise MetricInputError("The decision threshold must be finite.")

    predictions = (validated_scores >= threshold).astype(int)
    true_negative, false_positive, false_negative, true_positive = confusion_matrix(
        validated_labels, predictions, labels=[0, 1]
    ).ravel()
    flagged_count = int(predictions.sum())

    return {
        "threshold": float(threshold),
        "precision": float(precision_score(validated_labels, predictions, zero_division=0)),
        "recall": float(recall_score(validated_labels, predictions, zero_division=0)),
        "f1": float(f1_score(validated_labels, predictions, zero_division=0)),
        "flagged_count": flagged_count,
        "flag_rate": float(flagged_count / len(predictions)),
        "true_negative": int(true_negative),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
        "true_positive": int(true_positive),
    }


def select_f1_threshold(labels: Any, scores: Any) -> float:
    """Select a validation-only threshold that maximises F1 deterministically.

    Exact F1 ties prefer greater precision, then the higher threshold.  The latter
    avoids increasing the review queue when the primary objective is unchanged.
    """
    validated_labels, validated_scores = _validated_labels_and_scores(labels, scores)
    precision, recall, thresholds = precision_recall_curve(validated_labels, validated_scores)
    f1_values = np.divide(
        2.0 * precision[:-1] * recall[:-1],
        precision[:-1] + recall[:-1],
        out=np.zeros_like(thresholds),
        where=(precision[:-1] + recall[:-1]) > 0,
    )
    best_f1 = float(np.max(f1_values))
    f1_candidates = np.flatnonzero(np.isclose(f1_values, best_f1))
    best_precision = float(np.max(precision[f1_candidates]))
    precision_candidates = f1_candidates[
        np.isclose(precision[f1_candidates], best_precision)
    ]
    selected_index = int(precision_candidates[np.argmax(thresholds[precision_candidates])])
    return float(thresholds[selected_index])


def evaluate_binary_scores(labels: Any, scores: Any) -> dict[str, Any]:
    """Return ranking and threshold metrics without fitting or mutating a model."""
    validated_labels, validated_scores = _validated_labels_and_scores(labels, scores)
    f1_threshold = select_f1_threshold(validated_labels, validated_scores)
    f1_metrics = threshold_metrics(validated_labels, validated_scores, f1_threshold)
    f1_metrics["selection_objective"] = "maximum_validation_f1"
    f1_metrics["tie_breaker"] = "higher_precision_then_higher_threshold"

    return {
        "roc_auc": float(roc_auc_score(validated_labels, validated_scores)),
        "pr_auc": float(average_precision_score(validated_labels, validated_scores)),
        "default_threshold_0_5": threshold_metrics(validated_labels, validated_scores, 0.5),
        "validation_f1_threshold": f1_metrics,
    }


def evaluate_fixed_threshold_scores(labels: Any, scores: Any, threshold: float) -> dict[str, Any]:
    """Evaluate a preselected operating threshold without selecting a new one.

    This is deliberately separate from ``evaluate_binary_scores`` so final test
    evaluation cannot accidentally tune a threshold on held-out labels.
    """
    validated_labels, validated_scores = _validated_labels_and_scores(labels, scores)
    return {
        "roc_auc": float(roc_auc_score(validated_labels, validated_scores)),
        "pr_auc": float(average_precision_score(validated_labels, validated_scores)),
        "fixed_threshold": threshold_metrics(validated_labels, validated_scores, threshold),
    }

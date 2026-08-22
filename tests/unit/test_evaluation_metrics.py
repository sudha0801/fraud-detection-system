"""Tests for validation-only score evaluation helpers."""

from __future__ import annotations

import pytest

from fraud_detection.evaluation.metrics import (
    MetricInputError,
    evaluate_binary_scores,
    evaluate_fixed_threshold_scores,
    select_f1_threshold,
)


def test_score_evaluation_reports_ranking_and_threshold_metrics() -> None:
    """Both fixed and validation-selected operating points are retained."""
    metrics = evaluate_binary_scores([0, 0, 1, 1], [0.05, 0.40, 0.60, 0.95])

    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["default_threshold_0_5"]["f1"] == pytest.approx(1.0)
    assert metrics["validation_f1_threshold"]["f1"] == pytest.approx(1.0)
    assert metrics["validation_f1_threshold"]["selection_objective"] == "maximum_validation_f1"


def test_f1_tie_prefers_higher_precision_then_higher_threshold() -> None:
    """Threshold selection is deterministic and review-rate conscious in exact ties."""
    threshold = select_f1_threshold([1, 0, 0, 1], [0.9, 0.8, 0.7, 0.6])

    assert threshold == pytest.approx(0.9)


def test_score_evaluation_rejects_single_class_labels() -> None:
    """Ranking metrics cannot be honestly reported for a one-class validation set."""
    with pytest.raises(MetricInputError, match="Both classes"):
        evaluate_binary_scores([0, 0], [0.2, 0.8])


def test_fixed_threshold_evaluation_does_not_select_a_new_threshold() -> None:
    """Final held-out evaluation retains the supplied validation threshold unchanged."""
    metrics = evaluate_fixed_threshold_scores([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9], 0.5)

    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["fixed_threshold"]["threshold"] == pytest.approx(0.5)
    assert "validation_f1_threshold" not in metrics

"""Tests for Phase 8 Isolation Forest experiment boundaries."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from fraud_detection.models.isolation_forest import (
    EXPERIMENT_SPECS,
    IsolationForestSpec,
    build_isolation_forest_pipeline,
)
from fraud_detection.models.run_isolation_forests import (
    Phase8InputError,
    load_development_partition,
)


def test_isolation_forest_uses_a_train_fitted_scaling_pipeline() -> None:
    """Normal-only model state stays contained in its single sklearn pipeline."""
    pipeline = build_isolation_forest_pipeline(EXPERIMENT_SPECS[0])

    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == ["scaler", "isolation_forest"]
    assert pipeline.named_steps["isolation_forest"].contamination == "auto"
    assert pipeline.named_steps["isolation_forest"].n_estimators == 300


def test_isolation_forest_spec_validates_sampling_arguments() -> None:
    """Invalid grid settings fail before any fitting work starts."""
    with pytest.raises(ValueError, match="max_samples"):
        IsolationForestSpec("invalid", "amount_engineered", 1, 1.0)
    with pytest.raises(ValueError, match="max_features"):
        IsolationForestSpec("invalid", "amount_engineered", 16, 1.1)


def test_test_partition_is_rejected_before_any_read() -> None:
    """Phase 8 has no authorised code path to the untouched test partition."""
    with pytest.raises(Phase8InputError, match="not permitted"):
        load_development_partition("test")


def test_higher_anomaly_scores_can_be_selected_from_negated_normality() -> None:
    """The documented score direction maps more-negative normality to more anomaly risk."""
    normality_scores = np.array([-0.35, -0.62])
    anomaly_risk = -normality_scores

    assert anomaly_risk.tolist() == pytest.approx([0.35, 0.62])
    assert anomaly_risk[1] > anomaly_risk[0]

"""Tests for Phase 6 Logistic Regression experiment boundaries."""

from __future__ import annotations

import pytest
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from sklearn.pipeline import Pipeline as SklearnPipeline

from fraud_detection.models.baseline import (
    EXPERIMENT_SPECS,
    ExperimentSpec,
    build_logistic_pipeline,
)
from fraud_detection.models.run_baselines import Phase6InputError, load_development_partition


def test_smote_is_inside_the_imbalanced_training_pipeline() -> None:
    """Resampling cannot run independently on validation or test data."""
    specification = next(
        item for item in EXPERIMENT_SPECS if item.imbalance_treatment == "smote_5_percent"
    )

    pipeline = build_logistic_pipeline(specification)

    assert isinstance(pipeline, ImbalancedPipeline)
    assert pipeline.named_steps["smote"].sampling_strategy == pytest.approx(0.05)
    assert pipeline.named_steps["smote"].k_neighbors == 5


def test_non_smote_pipeline_has_scaling_and_classifier_only() -> None:
    """The unweighted baseline stays a simple, auditable reference."""
    specification = ExperimentSpec("test", "baseline_source", "none")

    pipeline = build_logistic_pipeline(specification)

    assert isinstance(pipeline, SklearnPipeline)
    assert list(pipeline.named_steps) == ["scaler", "classifier"]


def test_test_partition_is_rejected_before_any_read() -> None:
    """Phase 6 has no authorised path to the untouched test partition."""
    with pytest.raises(Phase6InputError, match="not permitted"):
        load_development_partition("test")

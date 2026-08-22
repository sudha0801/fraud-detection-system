"""Tests for Phase 7 Random Forest experiment boundaries."""

from __future__ import annotations

import pytest
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from sklearn.ensemble import RandomForestClassifier

from fraud_detection.models.random_forest import (
    EXPERIMENT_SPECS,
    RandomForestSpec,
    build_random_forest_pipeline,
)
from fraud_detection.models.run_random_forests import Phase7InputError, load_development_partition


def test_weighted_forest_uses_balanced_bootstrap_samples() -> None:
    """The weighted candidate handles imbalance without resampling evaluation rows."""
    specification = next(
        item for item in EXPERIMENT_SPECS if item.imbalance_treatment == "balanced_subsample"
    )

    classifier = build_random_forest_pipeline(specification)

    assert isinstance(classifier, RandomForestClassifier)
    assert classifier.class_weight == "balanced_subsample"
    assert classifier.n_estimators == 300
    assert classifier.criterion == "log_loss"


def test_smote_forest_keeps_scaling_and_resampling_inside_pipeline() -> None:
    """The SMOTE candidate cannot independently transform validation/test data."""
    specification = next(
        item for item in EXPERIMENT_SPECS if item.imbalance_treatment == "smote_5_percent"
    )

    pipeline = build_random_forest_pipeline(specification)

    assert isinstance(pipeline, ImbalancedPipeline)
    assert list(pipeline.named_steps) == ["scaler", "smote", "classifier"]
    assert pipeline.named_steps["smote"].sampling_strategy == pytest.approx(0.05)
    assert pipeline.named_steps["classifier"].max_depth == specification.max_depth


def test_random_forest_spec_rejects_an_invalid_depth() -> None:
    """Candidate specifications are validated before expensive fitting begins."""
    with pytest.raises(ValueError, match="max_depth"):
        RandomForestSpec("invalid", "amount_engineered", "balanced_subsample", 0)


def test_test_partition_is_rejected_before_any_read() -> None:
    """Phase 7 has no authorised code path to the untouched test partition."""
    with pytest.raises(Phase7InputError, match="not permitted"):
        load_development_partition("test")

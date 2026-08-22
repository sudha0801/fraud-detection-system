"""Tests for Phase 5 stateless fraud-data feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data.profile import EXPECTED_COLUMNS
from fraud_detection.features.engineering import (
    AMOUNT_IS_ZERO_COLUMN,
    AMOUNT_LOG1P_COLUMN,
    FeatureValidationError,
    create_features,
    get_feature_columns,
)


def _source_frame(*, include_target: bool = True) -> pd.DataFrame:
    """Build a small valid transaction frame without depending on raw project data."""
    frame = pd.DataFrame({column: [0.0, 0.0] for column in EXPECTED_COLUMNS})
    frame["Time"] = [0.0, 7200.0]
    frame["Amount"] = [0.0, np.e - 1.0]
    frame["Class"] = [0, 1]
    return frame if include_target else frame.drop(columns="Class")


def test_stateless_features_work_without_target_values() -> None:
    """The scoring-time transform does not require or access Class."""
    unlabelled = _source_frame(include_target=False)

    featured = create_features(unlabelled)

    assert "Class" not in featured
    assert featured[AMOUNT_LOG1P_COLUMN].tolist() == pytest.approx([0.0, 1.0])
    assert featured[AMOUNT_IS_ZERO_COLUMN].tolist() == [1, 0]


def test_engineered_model_set_replaces_raw_amount_with_two_safe_features() -> None:
    """The model set is explicit and cannot accidentally include the target."""
    columns = get_feature_columns("amount_engineered")

    assert len(columns) == 31
    assert "Class" not in columns
    assert "Amount" not in columns
    assert AMOUNT_LOG1P_COLUMN in columns
    assert AMOUNT_IS_ZERO_COLUMN in columns


def test_negative_amount_is_rejected_before_logarithm() -> None:
    """Input validation protects the log transform and prediction contract."""
    invalid = _source_frame()
    invalid.loc[0, "Amount"] = -1.0

    with pytest.raises(FeatureValidationError, match="Amount must be non-negative"):
        create_features(invalid)

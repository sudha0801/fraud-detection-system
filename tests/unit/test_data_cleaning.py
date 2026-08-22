"""Unit tests for Phase 4 data validation and duplicate handling."""

from __future__ import annotations

import pandas as pd
import pytest

from fraud_detection.data.clean import DataValidationError, clean_raw_frame, validate_raw_frame
from fraud_detection.data.profile import EXPECTED_COLUMNS


def _source_row(
    *, class_value: str = "0", amount: float = 1.0, time: float = 0.0
) -> dict[str, object]:
    """Build a small schema-valid source row for cleaning tests."""
    row: dict[str, object] = {column: 0.0 for column in EXPECTED_COLUMNS}
    row["Time"] = time
    row["Amount"] = amount
    row["Class"] = class_value
    return row


def test_cleaning_removes_exact_duplicates_and_preserves_binary_target() -> None:
    """Only redundant full rows are removed; the clean target is typed as int8."""
    frame = pd.DataFrame(
        [
            _source_row(time=1.0),
            _source_row(time=1.0),
            _source_row(class_value="1", amount=5.0, time=2.0),
            _source_row(class_value="1", amount=5.0, time=2.0),
        ]
    )

    clean_frame, audit = clean_raw_frame(frame)

    assert len(clean_frame) == 2
    assert str(clean_frame["Class"].dtype) == "int8"
    assert audit["rows_removed"] == 2
    assert audit["duplicate_analysis"]["excess_exact_duplicates_by_class"] == {"0": 1, "1": 1}
    assert audit["duplicate_analysis"]["feature_duplicate_groups_with_label_conflicts"] == 0


def test_conflicting_feature_duplicate_labels_are_rejected() -> None:
    """The pipeline refuses to silently choose a label for the same feature vector."""
    frame = pd.DataFrame(
        [
            _source_row(class_value="0", time=1.0),
            _source_row(class_value="1", time=1.0),
        ]
    )

    with pytest.raises(DataValidationError, match="contradictory target labels"):
        clean_raw_frame(frame)


def test_validation_rejects_non_binary_or_negative_source_values() -> None:
    """Source-data constraints are explicit before any output is written."""
    invalid_target = pd.DataFrame([_source_row(class_value="2")])
    with pytest.raises(DataValidationError, match="Class must contain"):
        validate_raw_frame(invalid_target)

    negative_amount = pd.DataFrame([_source_row(amount=-1.0)])
    with pytest.raises(DataValidationError, match="Amount contains negative"):
        validate_raw_frame(negative_amount)

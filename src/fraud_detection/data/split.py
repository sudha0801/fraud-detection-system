"""Chronological model-development splits with timestamp-boundary protection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.data.profile import TARGET_COLUMN

TIME_COLUMN = "Time"
SPLIT_NAMES = ("train", "validation", "test")


class SplitValidationError(ValueError):
    """Raised when a chronological hold-out cannot safely be constructed."""


@dataclass(frozen=True)
class ChronologicalSplitConfig:
    """Frozen allocation for the project model-development dataset."""

    train_fraction: float = 0.70
    validation_fraction: float = 0.15

    @property
    def test_fraction(self) -> float:
        """Return the remainder reserved for a final untouched evaluation."""
        return 1.0 - self.train_fraction - self.validation_fraction

    def validate(self) -> None:
        """Reject an invalid three-way allocation before touching the input data."""
        fractions = (self.train_fraction, self.validation_fraction, self.test_fraction)
        if any(fraction <= 0.0 for fraction in fractions):
            raise SplitValidationError(
                "Train, validation, and test fractions must all be positive."
            )


def _validate_split_input(frame: pd.DataFrame) -> None:
    """Validate required chronological and binary-target fields."""
    required = {TIME_COLUMN, TARGET_COLUMN}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SplitValidationError(f"Missing required split columns: {missing}.")

    time_values = pd.to_numeric(frame[TIME_COLUMN], errors="raise")
    if time_values.isna().any() or not np.isfinite(time_values.to_numpy()).all():
        raise SplitValidationError("Time must contain only finite, non-missing values.")
    if (time_values < 0).any():
        raise SplitValidationError("Time must be non-negative elapsed seconds.")

    target_values = pd.to_numeric(frame[TARGET_COLUMN], errors="raise")
    if target_values.isna().any() or set(target_values.unique()) - {0, 1}:
        raise SplitValidationError("Class must contain only binary values 0 and 1.")


def _cut_before_timestamp(ordered: pd.DataFrame, nominal_cut: int) -> int:
    """Move a cut to the first row that has its nominal boundary timestamp.

    All records sharing that timestamp go to the later partition. This ensures
    an event time cannot appear in both training and evaluation data.
    """
    if nominal_cut <= 0 or nominal_cut >= len(ordered):
        raise SplitValidationError("A requested split boundary falls outside the dataset.")
    boundary_timestamp = ordered.iloc[nominal_cut][TIME_COLUMN]
    return int(ordered[TIME_COLUMN].searchsorted(boundary_timestamp, side="left"))


def _partition_summary(partition: pd.DataFrame) -> dict[str, float | int]:
    """Return aggregate partition facts without exposing transaction records."""
    row_count = int(len(partition))
    fraud_count = int(partition[TARGET_COLUMN].sum())
    return {
        "row_count": row_count,
        "legitimate_count": row_count - fraud_count,
        "fraud_count": fraud_count,
        "fraud_rate": fraud_count / row_count,
        "start_time_seconds": float(partition[TIME_COLUMN].min()),
        "end_time_seconds": float(partition[TIME_COLUMN].max()),
    }


def _validate_partitions(partitions: dict[str, pd.DataFrame], source_row_count: int) -> None:
    """Prove no row loss, empty partition, class loss, or time overlap occurred."""
    if set(partitions) != set(SPLIT_NAMES):
        raise SplitValidationError("Chronological split did not create all required partitions.")
    if sum(len(partition) for partition in partitions.values()) != source_row_count:
        raise SplitValidationError("Chronological split lost or duplicated source rows.")

    for name in SPLIT_NAMES:
        partition = partitions[name]
        if partition.empty:
            raise SplitValidationError(f"{name} partition is empty.")
        if partition[TARGET_COLUMN].nunique() != 2:
            raise SplitValidationError(f"{name} partition does not contain both target classes.")

    if partitions["train"][TIME_COLUMN].max() >= partitions["validation"][TIME_COLUMN].min():
        raise SplitValidationError("Train and validation partitions share a timestamp.")
    if partitions["validation"][TIME_COLUMN].max() >= partitions["test"][TIME_COLUMN].min():
        raise SplitValidationError("Validation and test partitions share a timestamp.")


def chronological_holdout(
    frame: pd.DataFrame, config: ChronologicalSplitConfig | None = None
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Split clean data before feature engineering using strictly ordered time windows."""
    split_config = config or ChronologicalSplitConfig()
    split_config.validate()
    _validate_split_input(frame)

    ordered = frame.sort_values(TIME_COLUMN, kind="stable").reset_index(drop=True)
    source_row_count = len(ordered)
    nominal_train_cut = int(source_row_count * split_config.train_fraction)
    nominal_validation_cut = int(
        source_row_count * (split_config.train_fraction + split_config.validation_fraction)
    )
    train_cut = _cut_before_timestamp(ordered, nominal_train_cut)
    validation_cut = _cut_before_timestamp(ordered, nominal_validation_cut)
    if not 0 < train_cut < validation_cut < source_row_count:
        raise SplitValidationError("Timestamp adjustment produced an invalid partition boundary.")

    partitions = {
        "train": ordered.iloc[:train_cut].copy(),
        "validation": ordered.iloc[train_cut:validation_cut].copy(),
        "test": ordered.iloc[validation_cut:].copy(),
    }
    _validate_partitions(partitions, source_row_count)

    manifest = {
        "manifest_schema_version": 2,
        "protocol": "chronological_holdout_shared_timestamps_assigned_to_later_partition",
        "split_before_feature_engineering": True,
        "time_column": TIME_COLUMN,
        "target_column": TARGET_COLUMN,
        "requested_fractions": {
            "train": split_config.train_fraction,
            "validation": split_config.validation_fraction,
            "test": split_config.test_fraction,
        },
        "nominal_row_cut_indices": {
            "train_end_exclusive": nominal_train_cut,
            "validation_end_exclusive": nominal_validation_cut,
        },
        "actual_row_cut_indices": {
            "train_end_exclusive": train_cut,
            "validation_end_exclusive": validation_cut,
        },
        "timestamp_boundary_policy": (
            "Rows sharing a nominal boundary timestamp are assigned to the later partition."
        ),
        "partitions": {name: _partition_summary(partitions[name]) for name in SPLIT_NAMES},
        "test_set_policy": (
            "The test partition is reserved for one final evaluation after model and threshold "
            "selection."
        ),
    }
    return partitions, manifest

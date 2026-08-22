"""Validate and clean the approved raw dataset without modifying its source file."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.data.acquire import RAW_FILENAME
from fraud_detection.data.profile import EXPECTED_COLUMNS, TARGET_COLUMN, load_raw_dataset
from fraud_detection.paths import PROCESSED_DATA_DIRECTORY, RAW_DATA_DIRECTORY, REPORT_DIRECTORY

CLEAN_FILENAME = "creditcard_clean.csv.gz"
CLEANING_AUDIT_FILENAME = "cleaning_audit.json"


class DataValidationError(ValueError):
    """Raised when a dataset does not meet the approved source-data contract."""


def _normalise_target_value(value: object) -> str:
    """Represent ARFF byte/string target values consistently for validation."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def convert_binary_target(target: pd.Series) -> pd.Series:
    """Validate OpenML's nominal class values and convert them to ``int8``."""
    normalised = target.map(_normalise_target_value)
    unexpected_values = sorted(set(normalised.dropna()) - {"0", "1"})
    if target.isna().any() or unexpected_values:
        raise DataValidationError(
            "Class must contain only the non-missing binary values '0' and '1'; "
            f"unexpected values: {unexpected_values}."
        )
    return normalised.astype("int8")


def validate_raw_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate raw schema/value constraints and return a typed copy.

    This function intentionally performs no imputation, scaling, feature
    engineering, or resampling. Those transformations must happen only after
    the model split in later phases.
    """
    if list(frame.columns) != EXPECTED_COLUMNS:
        raise DataValidationError(
            "Unexpected raw schema. Expected the approved OpenML 1597 columns; "
            f"received {list(frame.columns)}."
        )

    validated = frame.copy()
    validated[TARGET_COLUMN] = convert_binary_target(validated[TARGET_COLUMN])
    feature_columns = [column for column in EXPECTED_COLUMNS if column != TARGET_COLUMN]

    for column in feature_columns:
        numeric_values = pd.to_numeric(validated[column], errors="raise")
        if numeric_values.isna().any():
            raise DataValidationError(
                f"{column} contains missing values; no imputation is approved."
            )
        if not np.isfinite(numeric_values).all():
            raise DataValidationError(f"{column} contains non-finite values.")
        validated[column] = numeric_values.astype("float64")

    for column in ("Time", "Amount"):
        if (validated[column] < 0).any():
            raise DataValidationError(
                f"{column} contains negative values contrary to the source contract."
            )

    return validated


def _count_by_class(target: pd.Series) -> dict[str, int]:
    """Return stable binary-class counts for an audit record."""
    counts = target.value_counts().sort_index()
    return {str(class_value): int(counts.get(class_value, 0)) for class_value in (0, 1)}


def analyse_duplicates(frame: pd.DataFrame) -> dict[str, Any]:
    """Characterise full-row duplicates and detect feature/label conflicts."""
    feature_columns = [column for column in frame.columns if column != TARGET_COLUMN]
    excess_exact_duplicates = frame.duplicated(keep="first")
    exact_group_members = frame.duplicated(keep=False)
    feature_group_members = frame.duplicated(subset=feature_columns, keep=False)

    exact_groups = frame.loc[exact_group_members].groupby(
        list(frame.columns), dropna=False, sort=False
    )
    feature_groups = frame.loc[feature_group_members].groupby(
        feature_columns, dropna=False, sort=False
    )
    conflicting_feature_groups = int((feature_groups[TARGET_COLUMN].nunique() > 1).sum())

    return {
        "exact_duplicate_group_count": int(exact_groups.ngroups),
        "feature_duplicate_group_count": int(feature_groups.ngroups),
        "rows_in_exact_duplicate_groups": int(exact_group_members.sum()),
        "rows_in_feature_duplicate_groups": int(feature_group_members.sum()),
        "excess_exact_duplicate_rows": int(excess_exact_duplicates.sum()),
        "excess_exact_duplicates_by_class": _count_by_class(
            frame.loc[excess_exact_duplicates, TARGET_COLUMN]
        ),
        "feature_duplicate_groups_with_label_conflicts": conflicting_feature_groups,
    }


def clean_raw_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create a clean derived dataset and an auditable record of every decision."""
    validated = validate_raw_frame(frame)
    duplicate_analysis = analyse_duplicates(validated)

    if duplicate_analysis["feature_duplicate_groups_with_label_conflicts"]:
        raise DataValidationError(
            "Feature-identical records have contradictory target labels. Exact duplicate removal "
            "is not safe until the conflict is investigated."
        )

    clean_frame = validated.drop_duplicates(keep="first").reset_index(drop=True)
    if clean_frame.duplicated().any():
        raise RuntimeError("Exact duplicate removal did not produce a unique derived dataset.")

    raw_row_count = int(len(validated))
    clean_row_count = int(len(clean_frame))
    clean_target_counts = _count_by_class(clean_frame[TARGET_COLUMN])
    audit = {
        "audit_schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "raw_row_count": raw_row_count,
        "clean_row_count": clean_row_count,
        "rows_removed": raw_row_count - clean_row_count,
        "target_conversion": "OpenML ARFF nominal strings '0'/'1' validated and converted to int8.",
        "missing_value_policy": (
            "No imputation: the approved raw source contains no missing values."
        ),
        "numeric_validity_policy": (
            "All feature values must be finite; Time and Amount must be non-negative."
        ),
        "duplicate_strategy": "drop-exact",
        "duplicate_decision": (
            "Exact duplicates are removed only from the derived clean dataset to reduce split "
            "leakage. The immutable raw source is retained unchanged."
        ),
        "duplicate_analysis": duplicate_analysis,
        "clean_target_counts": clean_target_counts,
        "clean_fraud_rate": clean_target_counts["1"] / clean_row_count,
    }
    return clean_frame, audit


def load_clean_dataset(data_path: Path) -> pd.DataFrame:
    """Load a derived clean dataset and re-validate its schema/value contract."""
    frame = pd.read_csv(data_path)
    return validate_raw_frame(frame)


def write_clean_outputs(
    clean_frame: pd.DataFrame,
    audit: dict[str, Any],
    clean_data_path: Path,
    audit_path: Path,
) -> None:
    """Persist derived data and a JSON cleaning audit, keeping raw data untouched."""
    clean_data_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    clean_frame.to_csv(clean_data_path, index=False, compression="gzip")
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    """Run the reproducible raw-to-clean transformation from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-data-path",
        type=Path,
        default=RAW_DATA_DIRECTORY / RAW_FILENAME,
        help="Immutable OpenML ARFF input file.",
    )
    parser.add_argument(
        "--clean-data-path",
        type=Path,
        default=PROCESSED_DATA_DIRECTORY / CLEAN_FILENAME,
        help="Derived compressed CSV output path.",
    )
    parser.add_argument(
        "--audit-path",
        type=Path,
        default=REPORT_DIRECTORY / CLEANING_AUDIT_FILENAME,
        help="JSON cleaning-audit output path.",
    )
    arguments = parser.parse_args()

    if not arguments.raw_data_path.exists():
        parser.error("Raw data is missing. Run `python -m fraud_detection.data.acquire` first.")

    clean_frame, audit = clean_raw_frame(load_raw_dataset(arguments.raw_data_path))
    write_clean_outputs(clean_frame, audit, arguments.clean_data_path, arguments.audit_path)
    print(f"Clean dataset written: {arguments.clean_data_path}")
    print(f"Cleaning audit written: {arguments.audit_path}")
    print(f"Rows retained: {audit['clean_row_count']:,}")
    print(f"Rows removed: {audit['rows_removed']:,}")


if __name__ == "__main__":
    main()

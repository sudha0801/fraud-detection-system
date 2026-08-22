"""Create a reproducible, non-mutating quality profile of the approved raw data."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import arff

from fraud_detection.data.acquire import RAW_FILENAME, file_checksum
from fraud_detection.paths import RAW_DATA_DIRECTORY, REPORT_DIRECTORY

TARGET_COLUMN = "Class"
EXPECTED_COLUMNS = ["Time", *[f"V{index}" for index in range(1, 29)], "Amount", TARGET_COLUMN]


def _decode_bytes(value: Any) -> Any:
    """Decode ARFF nominal values while preserving missing values."""
    return value.decode("utf-8") if isinstance(value, bytes) else value


def load_raw_dataset(data_path: Path) -> pd.DataFrame:
    """Load the source ARFF as a DataFrame without cleaning or feature engineering."""
    records, _ = arff.loadarff(data_path)
    frame = pd.DataFrame(records)
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].map(_decode_bytes)
    return frame


def _numeric_summary(series: pd.Series) -> dict[str, float]:
    """Summarise a numeric series with JSON-compatible values."""
    quantiles = series.quantile([0.0, 0.01, 0.25, 0.50, 0.75, 0.99, 1.0])
    return {
        "minimum": float(quantiles.loc[0.0]),
        "p01": float(quantiles.loc[0.01]),
        "p25": float(quantiles.loc[0.25]),
        "median": float(quantiles.loc[0.50]),
        "p75": float(quantiles.loc[0.75]),
        "p99": float(quantiles.loc[0.99]),
        "maximum": float(quantiles.loc[1.0]),
        "mean": float(series.mean()),
        "standard_deviation": float(series.std()),
    }


def _time_ordered_split_feasibility(frame: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Show whether a chronological 70/15/15 split contains enough fraud cases.

    This is a planning diagnostic, not a final model split implementation. It
    preserves transaction ordering and makes the small two-day time horizon
    explicit before later modelling decisions are made.
    """
    ordered = frame.sort_values("Time", kind="stable").reset_index(drop=True)
    total_rows = len(ordered)
    boundaries = (0, int(total_rows * 0.70), int(total_rows * 0.85), total_rows)
    partitions = ("train", "validation", "test")
    summary: dict[str, dict[str, float | int]] = {}

    for name, start, end in zip(partitions, boundaries[:-1], boundaries[1:], strict=True):
        subset = ordered.iloc[start:end]
        target = pd.to_numeric(subset[TARGET_COLUMN], errors="raise").astype("int8")
        fraud_count = int(target.sum())
        row_count = int(len(subset))
        summary[name] = {
            "row_count": row_count,
            "fraud_count": fraud_count,
            "fraud_rate": fraud_count / row_count,
            "start_time_seconds": float(subset["Time"].min()),
            "end_time_seconds": float(subset["Time"].max()),
        }

    return summary


def build_profile(frame: pd.DataFrame, data_path: Path) -> dict[str, Any]:
    """Return factual schema, quality, and class-imbalance observations."""
    if list(frame.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            "Unexpected raw schema. Expected the approved OpenML 1597 columns; "
            f"received {list(frame.columns)}."
        )

    target = pd.to_numeric(frame[TARGET_COLUMN], errors="raise").astype("int8")
    class_counts = target.value_counts().sort_index()
    numeric_columns = frame.select_dtypes(include=[np.number]).columns.tolist()
    missing_values = {column: int(frame[column].isna().sum()) for column in frame.columns}
    infinite_values = {
        column: int(np.isinf(frame[column]).sum())
        for column in numeric_columns
        if int(np.isinf(frame[column]).sum()) > 0
    }
    duplicate_rows = int(frame.duplicated().sum())
    constant_columns = [
        column for column in frame.columns if frame[column].nunique(dropna=False) <= 1
    ]

    fraud_count = int(class_counts.get(1, 0))
    legitimate_count = int(class_counts.get(0, 0))
    total_rows = int(len(frame))

    return {
        "profile_schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "raw_file": str(data_path.relative_to(data_path.parents[2])).replace("\\", "/"),
        "raw_file_bytes": data_path.stat().st_size,
        "raw_file_md5": file_checksum(data_path, "md5"),
        "raw_file_sha256": file_checksum(data_path),
        "schema": {
            "column_count": int(len(frame.columns)),
            "columns": frame.columns.tolist(),
            "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
            "target_column": TARGET_COLUMN,
            "feature_count": int(len(frame.columns) - 1),
            "all_non_target_columns_numeric": bool(
                all(
                    column in numeric_columns
                    for column in frame.columns
                    if column != TARGET_COLUMN
                )
            ),
        },
        "quality": {
            "row_count": total_rows,
            "missing_values_by_column": missing_values,
            "total_missing_values": int(sum(missing_values.values())),
            "duplicate_row_count": duplicate_rows,
            "infinite_values_by_column": infinite_values,
            "constant_columns": constant_columns,
        },
        "target_distribution": {
            "legitimate_count": legitimate_count,
            "fraud_count": fraud_count,
            "fraud_rate": fraud_count / total_rows,
            "legitimate_to_fraud_ratio": legitimate_count / fraud_count,
        },
        "time_ordered_split_feasibility": _time_ordered_split_feasibility(frame),
        "raw_numeric_observations": {
            "time_seconds": _numeric_summary(pd.to_numeric(frame["Time"], errors="raise")),
            "amount": _numeric_summary(pd.to_numeric(frame["Amount"], errors="raise")),
            "zero_amount_transaction_count": int((frame["Amount"] == 0).sum()),
            "negative_amount_transaction_count": int((frame["Amount"] < 0).sum()),
        },
    }


def write_profile(profile: dict[str, Any], report_path: Path) -> None:
    """Write a stable JSON quality report for review and later documentation."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    """Profile the downloaded source file without changing it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report-path",
        type=Path,
        default=REPORT_DIRECTORY / "data_profile.json",
        help="Location for the generated JSON report.",
    )
    arguments = parser.parse_args()
    data_path = RAW_DATA_DIRECTORY / RAW_FILENAME
    if not data_path.exists():
        parser.error("Raw data is missing. Run `python -m fraud_detection.data.acquire` first.")

    profile = build_profile(load_raw_dataset(data_path), data_path)
    write_profile(profile, arguments.report_path)
    print(f"Data profile written: {arguments.report_path}")
    print(f"Rows: {profile['quality']['row_count']:,}")
    print(f"Fraud rate: {profile['target_distribution']['fraud_rate']:.4%}")


if __name__ == "__main__":
    main()

"""Unit tests for factual Phase 4 EDA summaries."""

from __future__ import annotations

import pandas as pd

from fraud_detection.data.eda import build_eda_summary
from fraud_detection.data.profile import EXPECTED_COLUMNS


def _clean_row(
    *, class_value: int, time: float, amount: float, v1: float
) -> dict[str, float | int]:
    """Build a minimal clean-schema row for summary tests."""
    row: dict[str, float | int] = {column: 0.0 for column in EXPECTED_COLUMNS}
    row["Class"] = class_value
    row["Time"] = time
    row["Amount"] = amount
    row["V1"] = v1
    return row


def test_eda_summary_reports_class_amount_and_hourly_facts() -> None:
    """EDA output exposes data facts without requiring figure generation."""
    frame = pd.DataFrame(
        [
            _clean_row(class_value=0, time=0.0, amount=0.0, v1=-1.0),
            _clean_row(class_value=0, time=3599.0, amount=10.0, v1=-0.5),
            _clean_row(class_value=1, time=3600.0, amount=5.0, v1=1.0),
        ]
    ).astype({"Class": "int8"})

    summary = build_eda_summary(frame)

    assert summary["target_counts"] == {"0": 2, "1": 1}
    assert summary["fraud_rate"] == 1 / 3
    assert summary["amount_by_class"]["1"]["zero_amount_count"] == 0
    assert summary["hour_with_highest_observed_fraud_rate"]["elapsed_hour"] == 1
    assert summary["top_absolute_target_correlations"][0]["feature"] == "V1"

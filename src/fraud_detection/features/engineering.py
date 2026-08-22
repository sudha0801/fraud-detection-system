"""Stateless, prediction-time-safe features for the ULB fraud benchmark."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

PCA_COMPONENT_COLUMNS = [f"V{number}" for number in range(1, 29)]
SOURCE_FEATURE_COLUMNS = ["Time", *PCA_COMPONENT_COLUMNS, "Amount"]
AMOUNT_LOG1P_COLUMN = "Amount_log1p"
AMOUNT_IS_ZERO_COLUMN = "Amount_is_zero"
DERIVED_FEATURE_COLUMNS = [AMOUNT_LOG1P_COLUMN, AMOUNT_IS_ZERO_COLUMN]

MODEL_FEATURE_SETS = {
    "baseline_source": SOURCE_FEATURE_COLUMNS,
    "amount_engineered": [
        "Time",
        *PCA_COMPONENT_COLUMNS,
        AMOUNT_LOG1P_COLUMN,
        AMOUNT_IS_ZERO_COLUMN,
    ],
}


class FeatureValidationError(ValueError):
    """Raised when an input cannot support the approved stateless transforms."""


def _validated_source_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return numeric source fields after enforcing the scoring-time input contract."""
    missing = [column for column in SOURCE_FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise FeatureValidationError(f"Missing required feature columns: {missing}.")

    source_features = frame.loc[:, SOURCE_FEATURE_COLUMNS].apply(pd.to_numeric, errors="raise")
    if source_features.isna().any().any():
        raise FeatureValidationError("Feature input contains missing values.")
    if not np.isfinite(source_features.to_numpy()).all():
        raise FeatureValidationError("Feature input contains non-finite values.")
    if (source_features["Amount"] < 0).any():
        raise FeatureValidationError("Amount must be non-negative before applying log1p.")
    if (source_features["Time"] < 0).any():
        raise FeatureValidationError("Time must be non-negative elapsed seconds.")
    return source_features


def create_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic features without reading the target or other partition rows.

    The input may be labelled (training/evaluation) or unlabelled (future API
    prediction). This function does not fit parameters, calculate aggregate
    statistics, scale values, resample observations, or access target values.
    """
    source_features = _validated_source_features(frame)
    featured = frame.copy()
    featured[AMOUNT_LOG1P_COLUMN] = np.log1p(source_features["Amount"])
    featured[AMOUNT_IS_ZERO_COLUMN] = (source_features["Amount"] == 0.0).astype("int8")

    derived = featured.loc[:, DERIVED_FEATURE_COLUMNS].to_numpy()
    if not np.isfinite(derived).all():
        raise FeatureValidationError("Derived feature calculation produced a non-finite value.")
    return featured


def get_feature_columns(feature_set_name: str) -> list[str]:
    """Return a copy of an approved model input set, excluding labels by construction."""
    try:
        return list(MODEL_FEATURE_SETS[feature_set_name])
    except KeyError as error:
        available = ", ".join(MODEL_FEATURE_SETS)
        raise FeatureValidationError(
            f"Unknown feature set '{feature_set_name}'. Available sets: {available}."
        ) from error


def feature_catalog() -> list[dict[str, Any]]:
    """Provide machine-readable definitions, availability, and leakage rationale."""
    return [
        {
            "name": "V1-V28",
            "type": "source group",
            "count": len(PCA_COMPONENT_COLUMNS),
            "formula": "Provided unchanged by the approved source dataset.",
            "available_at_prediction_time": True,
            "uses_target": False,
            "leakage_rationale": (
                "Direct current-transaction fields; their original business semantics are "
                "anonymised."
            ),
            "included_in": ["baseline_source", "amount_engineered"],
        },
        {
            "name": "Time",
            "type": "source feature",
            "count": 1,
            "formula": "Elapsed seconds from the dataset's first recorded transaction.",
            "available_at_prediction_time": True,
            "uses_target": False,
            "leakage_rationale": (
                "Direct field from the current record; never recoded as calendar time or "
                "day-of-week."
            ),
            "included_in": ["baseline_source", "amount_engineered"],
        },
        {
            "name": "Amount",
            "type": "source feature",
            "count": 1,
            "formula": "Provided non-negative transaction amount.",
            "available_at_prediction_time": True,
            "uses_target": False,
            "leakage_rationale": "Direct current-transaction field.",
            "included_in": ["baseline_source"],
        },
        {
            "name": AMOUNT_LOG1P_COLUMN,
            "type": "derived feature",
            "count": 1,
            "formula": "log(1 + Amount)",
            "available_at_prediction_time": True,
            "uses_target": False,
            "leakage_rationale": (
                "Deterministic transform of the current amount; preserves zero values and "
                "uses no population statistic."
            ),
            "included_in": ["amount_engineered"],
        },
        {
            "name": AMOUNT_IS_ZERO_COLUMN,
            "type": "derived feature",
            "count": 1,
            "formula": "1 if Amount equals 0, otherwise 0.",
            "available_at_prediction_time": True,
            "uses_target": False,
            "leakage_rationale": "Deterministic indicator of the current transaction amount.",
            "included_in": ["amount_engineered"],
        },
        {
            "name": "Class",
            "type": "target",
            "count": 1,
            "formula": "Historical fraud label supplied by the source.",
            "available_at_prediction_time": False,
            "uses_target": True,
            "leakage_rationale": "Never included in a model feature set.",
            "included_in": [],
        },
    ]

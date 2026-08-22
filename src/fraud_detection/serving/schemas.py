"""FastAPI/Pydantic request and response schemas for current-transaction scoring."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from fraud_detection.features.engineering import PCA_COMPONENT_COLUMNS, SOURCE_FEATURE_COLUMNS


class _SourceTransactionBase(BaseModel):
    """Forbid labels and arbitrary fields while retaining exact source column names."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _reject_boolean_source_values(cls, values: Any) -> Any:
        """Prevent JSON booleans from being silently coerced to numeric model inputs."""
        if isinstance(values, dict):
            boolean_columns = [
                column for column in SOURCE_FEATURE_COLUMNS if isinstance(values.get(column), bool)
            ]
            if boolean_columns:
                raise ValueError(
                    "Source fields must be numeric, not booleans: " + ", ".join(boolean_columns)
                )
        return values

    @model_validator(mode="after")
    def _finite_source_values(self) -> _SourceTransactionBase:
        for column in SOURCE_FEATURE_COLUMNS:
            value = float(getattr(self, column))
            if not math.isfinite(value):
                raise ValueError(f"{column} must be finite.")
        return self

    def source_record(self) -> dict[str, float]:
        """Return exactly the unlabelled source transaction expected by feature engineering."""
        return {column: float(getattr(self, column)) for column in SOURCE_FEATURE_COLUMNS}


_transaction_fields: dict[str, tuple[type[float], Any]] = {
    "Time": (
        float,
        Field(
            ...,
            ge=0,
            allow_inf_nan=False,
            description="Elapsed seconds from the benchmark's first transaction.",
        ),
    ),
    "Amount": (
        float,
        Field(
            ...,
            ge=0,
            allow_inf_nan=False,
            description="Non-negative transaction amount.",
        ),
    ),
}
for _column in PCA_COMPONENT_COLUMNS:
    _transaction_fields[_column] = (
        float,
        Field(
            ...,
            allow_inf_nan=False,
            description="Anonymised source PCA component; required in benchmark feature order.",
        ),
    )

TransactionRequest = create_model(
    "TransactionRequest",
    __base__=_SourceTransactionBase,
    **_transaction_fields,
)


class PredictionResponse(BaseModel):
    """A transparent model result with an explicit human-review limitation."""

    request_id: str
    model_version: str
    score: float = Field(description="Model risk score, not a calibrated fraud probability.")
    review_recommended: bool
    review_threshold: float
    message: str
    human_review_required: Literal[True] = True
    decision_policy: str = "Human review recommendation only; no automated adverse action."


class HealthResponse(BaseModel):
    """Non-sensitive operational status for load balancers and local diagnosis."""

    status: Literal["ok"]
    model_version: str
    review_threshold: float


class ModelMetadataResponse(BaseModel):
    """Serving contract metadata for UI and API consumers."""

    model_version: str
    feature_set: str
    source_feature_columns: list[str]
    model_feature_columns: list[str]
    review_threshold: float
    artifact_sha256: str
    score_interpretation: str
    decision_policy: str

"""Safe local inference for the Phase 10 selected model artifact."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from fraud_detection.features.engineering import (
    MODEL_FEATURE_SETS,
    SOURCE_FEATURE_COLUMNS,
    FeatureValidationError,
    create_features,
    get_feature_columns,
)
from fraud_detection.paths import PROJECT_ROOT, REPORT_DIRECTORY


class ModelArtifactError(RuntimeError):
    """Raised when the persisted final model cannot be verified or loaded safely."""


class PredictionInputError(ValueError):
    """Raised when a live transaction violates the selected model input contract."""


def _serving_project_root() -> Path:
    """Resolve an explicit deployment root or retain the installed project's default root.

    A wheel installed into ``site-packages`` cannot infer a repository root from
    its own module path. A controlled deployment can therefore supply an
    absolute ``FRAUD_PROJECT_ROOT`` containing the immutable provenance reports
    and approved model mount. Native editable development keeps ``PROJECT_ROOT``.
    """
    configured_root = os.environ.get("FRAUD_PROJECT_ROOT")
    if configured_root is None:
        return PROJECT_ROOT
    root = Path(configured_root)
    if not root.is_absolute():
        raise ModelArtifactError("FRAUD_PROJECT_ROOT must be an absolute path when configured.")
    return root.resolve()


def _report_directory() -> Path:
    """Return the source-tree report directory or its explicit serving counterpart."""
    if os.environ.get("FRAUD_PROJECT_ROOT") is None:
        return REPORT_DIRECTORY
    return _serving_project_root() / "reports"


def _phase10_report_paths() -> tuple[Path, Path]:
    """Resolve required provenance reports when serving starts, not at module import time."""
    report_directory = _report_directory()
    return (
        report_directory / "phase-10-model-selection.json",
        report_directory / "phase-10-final-test-evaluation.json",
    )


@dataclass(frozen=True)
class PredictionResult:
    """A model score and a human-review recommendation, never an automated decision."""

    model_version: str
    score: float
    review_recommended: bool
    review_threshold: float
    message: str


def _read_json(path: Path) -> dict[str, Any]:
    """Read one required Phase 10 provenance report."""
    if not path.exists():
        raise ModelArtifactError(f"Required Phase 10 report is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ModelArtifactError(f"Phase 10 report must contain a JSON object: {path}")
    return payload


def _sha256_file(path: Path) -> str:
    """Calculate an artifact checksum without loading the entire file at once."""
    digest = hashlib.sha256()
    with path.open("rb") as artifact:
        while chunk := artifact.read(1_048_576):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_path(default_relative_path: str) -> Path:
    """Resolve an optional local override while retaining artifact checksum verification."""
    configured_path = os.environ.get("FRAUD_MODEL_ARTIFACT_PATH", default_relative_path)
    path = Path(configured_path)
    return path if path.is_absolute() else _serving_project_root() / path


def _validate_source_record(source_record: Mapping[str, Any]) -> dict[str, float]:
    """Enforce an exact current-transaction source schema before feature creation."""
    if not isinstance(source_record, Mapping):
        raise PredictionInputError("Prediction input must be a mapping of source fields.")
    received_columns = set(source_record)
    expected_columns = set(SOURCE_FEATURE_COLUMNS)
    missing = [column for column in SOURCE_FEATURE_COLUMNS if column not in received_columns]
    unexpected = sorted(received_columns - expected_columns)
    if missing or unexpected:
        details: list[str] = []
        if missing:
            details.append(f"missing fields: {missing}")
        if unexpected:
            details.append(f"unexpected fields: {unexpected}")
        raise PredictionInputError("Invalid prediction fields (" + "; ".join(details) + ").")

    validated: dict[str, float] = {}
    for column in SOURCE_FEATURE_COLUMNS:
        if isinstance(source_record[column], bool):
            raise PredictionInputError(f"{column} must be numeric, not a boolean.")
        try:
            value = float(source_record[column])
        except (TypeError, ValueError) as error:
            raise PredictionInputError(f"{column} must be numeric.") from error
        if not np.isfinite(value):
            raise PredictionInputError(f"{column} must be finite.")
        validated[column] = value
    return validated


class FraudRiskModelService:
    """Load the verified Phase 10 artifact and score one current transaction at a time."""

    def __init__(
        self,
        *,
        model: Any,
        feature_columns: list[str],
        model_version: str,
        review_threshold: float,
        artifact_path: Path,
        artifact_sha256: str,
    ) -> None:
        self._model = model
        self.feature_columns = tuple(feature_columns)
        self.model_version = model_version
        self.review_threshold = review_threshold
        self.artifact_path = artifact_path
        self.artifact_sha256 = artifact_sha256

    @classmethod
    def from_phase10_artifacts(cls) -> FraudRiskModelService:
        """Load only the model that Phase 10 selected and checksum-verified."""
        selection_report_path, final_report_path = _phase10_report_paths()
        selection_report = _read_json(selection_report_path)
        final_report = _read_json(final_report_path)
        selected_model = selection_report.get("selected_model")
        artifact_metadata = final_report.get("model_artifact")
        if not isinstance(selected_model, dict) or not isinstance(artifact_metadata, dict):
            raise ModelArtifactError(
                "Phase 10 reports do not contain a selected model and artifact."
            )

        feature_set = selected_model.get("feature_set")
        experiment_id = selected_model.get("experiment_id")
        threshold = selected_model.get("threshold")
        expected_relative_path = artifact_metadata.get("path")
        expected_sha256 = artifact_metadata.get("sha256")
        if (
            feature_set not in MODEL_FEATURE_SETS
            or not isinstance(experiment_id, str)
            or not isinstance(threshold, (int, float))
            or not isinstance(expected_relative_path, str)
            or not isinstance(expected_sha256, str)
        ):
            raise ModelArtifactError("Phase 10 selected-model metadata is incomplete or invalid.")

        artifact_path = _artifact_path(expected_relative_path)
        if not artifact_path.exists():
            raise ModelArtifactError(f"Final model artifact is missing: {artifact_path}")
        actual_sha256 = _sha256_file(artifact_path)
        if actual_sha256 != expected_sha256:
            raise ModelArtifactError(
                "Final model checksum does not match the Phase 10 final-evaluation record."
            )
        try:
            model = joblib.load(artifact_path)
        except Exception as error:  # noqa: BLE001 - re-raised as a stable service error
            raise ModelArtifactError(
                f"Could not load final model artifact: {artifact_path}"
            ) from error

        feature_columns = get_feature_columns(feature_set)
        expected_dimensions = len(feature_columns)
        model_dimensions = getattr(model, "n_features_in_", None)
        if model_dimensions != expected_dimensions or not hasattr(model, "predict_proba"):
            raise ModelArtifactError("Final model does not match the Phase 10 prediction contract.")
        return cls(
            model=model,
            feature_columns=feature_columns,
            model_version=f"phase10-{experiment_id}",
            review_threshold=float(threshold),
            artifact_path=artifact_path,
            artifact_sha256=actual_sha256,
        )

    def predict(self, source_record: Mapping[str, Any]) -> PredictionResult:
        """Score one unlabelled source transaction and return a review recommendation."""
        validated_source = _validate_source_record(source_record)
        source_frame = pd.DataFrame([validated_source], columns=SOURCE_FEATURE_COLUMNS)
        try:
            featured = create_features(source_frame)
        except FeatureValidationError as error:
            raise PredictionInputError(str(error)) from error
        model_input = featured.loc[:, self.feature_columns]
        score = float(self._model.predict_proba(model_input)[0, 1])
        if not np.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ModelArtifactError("Final model returned an invalid risk score.")
        review_recommended = score >= self.review_threshold
        message = (
            "Review recommended: the model risk score meets the configured review threshold."
            if review_recommended
            else "No model-triggered review recommendation at the configured threshold."
        )
        return PredictionResult(
            model_version=self.model_version,
            score=score,
            review_recommended=review_recommended,
            review_threshold=self.review_threshold,
            message=message,
        )

    def metadata(self) -> dict[str, Any]:
        """Return safe model contract metadata without exposing training or transaction data."""
        return {
            "model_version": self.model_version,
            "feature_set": "amount_engineered",
            "source_feature_columns": list(SOURCE_FEATURE_COLUMNS),
            "model_feature_columns": list(self.feature_columns),
            "review_threshold": self.review_threshold,
            "artifact_sha256": self.artifact_sha256,
            "score_interpretation": "Model risk score; not a calibrated fraud probability.",
            "decision_policy": "Human review recommendation only; no automated adverse action.",
        }


@lru_cache(maxsize=1)
def get_default_model_service() -> FraudRiskModelService:
    """Load one verified service instance per Python process."""
    return FraudRiskModelService.from_phase10_artifacts()

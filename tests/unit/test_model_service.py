"""Tests for Phase 11 scoring without opening any data partition."""

from __future__ import annotations

import pytest

from fraud_detection.features.engineering import SOURCE_FEATURE_COLUMNS, get_feature_columns
from fraud_detection.serving import model_service
from fraud_detection.serving.model_service import (
    FraudRiskModelService,
    ModelArtifactError,
    PredictionInputError,
)

EXPECTED_ARTIFACT_SHA256 = "114adb3fe16ec9c00be94474cc2d36fd84e048e9a569436d21393532a3098acf"


def _synthetic_source_record() -> dict[str, float]:
    """Build a current-transaction-shaped record without using project data."""
    record = {column: float(index) / 10 for index, column in enumerate(SOURCE_FEATURE_COLUMNS)}
    record["Time"] = 3_600.0
    record["Amount"] = 42.50
    return record


@pytest.fixture(scope="module")
def service() -> FraudRiskModelService:
    """Load the checksum-verified final artifact, never a train/validation/test partition."""
    return FraudRiskModelService.from_phase10_artifacts()


def test_phase10_artifact_metadata_matches_the_locked_serving_contract(
    service: FraudRiskModelService,
) -> None:
    """The serving layer uses the selected Phase 10 model and feature set exactly."""
    metadata = service.metadata()

    assert service.model_version == "phase10-rf_engineered_weighted_d20"
    assert service.review_threshold == pytest.approx(0.15)
    assert service.feature_columns == tuple(get_feature_columns("amount_engineered"))
    assert service.artifact_path.name == "fraud_risk_random_forest_phase10.joblib"
    assert service.artifact_sha256 == EXPECTED_ARTIFACT_SHA256
    assert metadata["source_feature_columns"] == SOURCE_FEATURE_COLUMNS
    assert "Class" not in metadata["source_feature_columns"]
    assert "Class" not in metadata["model_feature_columns"]
    assert metadata["review_threshold"] == pytest.approx(0.15)
    assert "Human review" in metadata["decision_policy"]


def test_synthetic_transaction_returns_a_bounded_score_and_review_contract(
    service: FraudRiskModelService,
) -> None:
    """A synthetic current record produces a recommendation, not an automated decision."""
    result = service.predict(_synthetic_source_record())

    assert result.model_version == service.model_version
    assert 0.0 <= result.score <= 1.0
    assert result.review_threshold == service.review_threshold
    assert result.review_recommended is (result.score >= result.review_threshold)
    assert result.message


def test_historical_class_label_is_rejected_at_the_service_boundary(
    service: FraudRiskModelService,
) -> None:
    """The target label must never become a live scoring input."""
    record = _synthetic_source_record() | {"Class": 1.0}

    with pytest.raises(PredictionInputError, match="Class"):
        service.predict(record)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("Amount", -0.01, "Amount must be non-negative"),
        ("Time", -1.0, "Time must be non-negative"),
    ],
)
def test_non_negative_source_contract_is_enforced(
    service: FraudRiskModelService, field: str, value: float, message: str
) -> None:
    """Feature creation rejects invalid time and amount values before model scoring."""
    record = _synthetic_source_record() | {field: value}

    with pytest.raises(PredictionInputError, match=message):
        service.predict(record)


def test_missing_source_fields_are_rejected_before_model_scoring(
    service: FraudRiskModelService,
) -> None:
    """Every current-transaction field is required by the locked feature contract."""
    record = _synthetic_source_record()
    record.pop("V1")

    with pytest.raises(PredictionInputError, match="missing fields"):
        service.predict(record)


def test_boolean_source_values_are_not_coerced_to_numbers(
    service: FraudRiskModelService,
) -> None:
    """A Python boolean must not silently become a model feature value of zero or one."""
    record = _synthetic_source_record() | {"V1": True}

    with pytest.raises(PredictionInputError, match="not a boolean"):
        service.predict(record)


def test_absolute_serving_root_override_supports_packaged_deployments(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    """A wheel deployment can explicitly locate its immutable reports and model mount."""
    monkeypatch.setenv("FRAUD_PROJECT_ROOT", str(tmp_path))

    assert model_service._serving_project_root() == tmp_path.resolve()


def test_phase10_report_paths_honor_the_explicit_serving_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    """Deployment report lookup happens at load time against the configured root."""
    monkeypatch.setenv("FRAUD_PROJECT_ROOT", str(tmp_path))

    selection_path, final_path = model_service._phase10_report_paths()

    assert selection_path == tmp_path / "reports" / "phase-10-model-selection.json"
    assert final_path == tmp_path / "reports" / "phase-10-final-test-evaluation.json"


def test_relative_serving_root_override_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """An ambiguous deployment-root setting cannot redirect model provenance lookup."""
    monkeypatch.setenv("FRAUD_PROJECT_ROOT", "relative-root")

    with pytest.raises(ModelArtifactError, match="absolute path"):
        model_service._serving_project_root()

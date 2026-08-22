"""Integration tests for the Phase 11 local fraud-risk review API."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from api.main import LOGGER, create_app
from fastapi.testclient import TestClient

from fraud_detection.features.engineering import SOURCE_FEATURE_COLUMNS, get_feature_columns
from fraud_detection.serving.model_service import FraudRiskModelService


def _synthetic_payload() -> dict[str, float]:
    """Build a valid unlabelled API payload without reading a project data partition."""
    payload = {column: float(index) / 10 for index, column in enumerate(SOURCE_FEATURE_COLUMNS)}
    payload["Time"] = 3_600.0
    payload["Amount"] = 42.50
    return payload


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Serve the real selected artifact through an in-process HTTP boundary."""
    service = FraudRiskModelService.from_phase10_artifacts()
    with TestClient(create_app(service)) as test_client:
        yield test_client


def test_health_reports_the_selected_verified_model(client: TestClient) -> None:
    """Health checks reveal the deployed version and fixed review threshold only."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": "phase10-rf_engineered_weighted_d20",
        "review_threshold": 0.15,
    }


def test_metadata_exposes_the_unlabelled_serving_contract(client: TestClient) -> None:
    """Consumers can inspect required fields without receiving data or labels."""
    response = client.get("/metadata")
    body = response.json()

    assert response.status_code == 200
    assert body["source_feature_columns"] == SOURCE_FEATURE_COLUMNS
    assert body["model_feature_columns"] == get_feature_columns("amount_engineered")
    assert body["review_threshold"] == pytest.approx(0.15)
    assert "Class" not in body["source_feature_columns"]
    assert "Class" not in body["model_feature_columns"]
    assert "Human review" in body["decision_policy"]


def test_predict_returns_a_human_review_recommendation(client: TestClient) -> None:
    """A valid current transaction receives a bounded score and no automated decision."""
    payload = _synthetic_payload()
    response = client.post("/predict", json=payload)
    body = response.json()

    assert response.status_code == 200
    assert body["request_id"]
    assert body["model_version"] == "phase10-rf_engineered_weighted_d20"
    assert 0.0 <= body["score"] <= 1.0
    assert body["review_threshold"] == pytest.approx(0.15)
    assert body["review_recommended"] is (body["score"] >= body["review_threshold"])
    assert body["human_review_required"] is True
    assert "Human review" in body["decision_policy"]
    assert body["message"]
    assert set(payload).isdisjoint(body)


def test_prediction_log_contains_no_raw_transaction_fields(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    """Operational logs retain only the safe result summary, never the submitted record."""
    caplog.set_level(logging.INFO, logger="fraud_detection.api")

    LOGGER.addHandler(caplog.handler)
    try:
        response = client.post("/predict", json=_synthetic_payload())
        api_messages = [
            record.getMessage() for record in caplog.records if record.name == "fraud_detection.api"
        ]
    finally:
        LOGGER.removeHandler(caplog.handler)

    assert response.status_code == 200
    assert any("prediction_completed" in message for message in api_messages)
    assert all("3600" not in message for message in api_messages)
    assert all("42.5" not in message for message in api_messages)
    assert all("V1=" not in message for message in api_messages)


def test_predict_rejects_the_historical_class_label(client: TestClient) -> None:
    """The API boundary forbids the target label before any model code runs."""
    response = client.post("/predict", json=_synthetic_payload() | {"Class": 1})

    assert response.status_code == 422
    assert "Class" in str(response.json()["detail"])


def test_predict_rejects_missing_required_source_field(client: TestClient) -> None:
    """An incomplete current transaction cannot be scored."""
    payload = _synthetic_payload()
    payload.pop("V1")

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert "V1" in str(response.json()["detail"])


def test_predict_rejects_boolean_source_values(client: TestClient) -> None:
    """JSON booleans must not be coerced to numeric model inputs by the API schema."""
    response = client.post("/predict", json=_synthetic_payload() | {"V1": True})

    assert response.status_code == 422
    assert "booleans" in str(response.json()["detail"])


@pytest.mark.parametrize("field", ["Time", "Amount"])
def test_predict_rejects_negative_source_values(client: TestClient, field: str) -> None:
    """The HTTP schema enforces the non-negative time and amount requirements."""
    payload: dict[str, Any] = _synthetic_payload() | {field: -1.0}

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert field in str(response.json()["detail"])

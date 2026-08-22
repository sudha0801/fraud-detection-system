"""Tests for the Streamlit client's strict API boundary helpers."""

from __future__ import annotations

import json
from typing import Any

import pytest
from app.streamlit_app import (
    DEFAULT_FRAUD_API_URL,
    SOURCE_FIELD_NAMES,
    InputValidationError,
    ModelResponseValidationError,
    get_api_url,
    request_prediction,
    validate_model_response,
    validate_transaction_payload,
)


def _valid_payload() -> dict[str, float]:
    return {field_name: float(index) for index, field_name in enumerate(SOURCE_FIELD_NAMES)}


def _valid_response() -> dict[str, Any]:
    return {
        "score": 0.91,
        "review_recommended": True,
        "review_threshold": 0.8,
        "model_version": "phase10-rf-v1",
        "message": "Human review is recommended.",
    }


def test_source_contract_contains_only_current_transaction_fields() -> None:
    """The UI never presents the historical Class label as an input."""
    assert SOURCE_FIELD_NAMES == ("Time", *(f"V{number}" for number in range(1, 29)), "Amount")
    assert "Class" not in SOURCE_FIELD_NAMES


def test_transaction_payload_rejects_the_historical_class_label() -> None:
    """A target label cannot cross the browser-to-API boundary."""
    payload = _valid_payload() | {"Class": 1.0}

    with pytest.raises(InputValidationError, match="Class"):
        validate_transaction_payload(payload)


def test_transaction_payload_enforces_non_negative_time_and_amount() -> None:
    """The UI follows the stateless scoring feature contract before sending a request."""
    payload = _valid_payload() | {"Time": -1.0}

    with pytest.raises(InputValidationError, match="Time"):
        validate_transaction_payload(payload)


def test_model_response_requires_the_review_contract() -> None:
    """Malformed response data is not presented as a recommendation."""
    response = _valid_response()
    response.pop("review_threshold")

    with pytest.raises(ModelResponseValidationError, match="review_threshold"):
        validate_model_response(response)


def test_model_response_rejects_invalid_score_types() -> None:
    """Response-contract violations do not become browser-visible recommendations."""
    response = _valid_response() | {"score": True}

    with pytest.raises(ModelResponseValidationError, match="score"):
        validate_model_response(response)


def test_model_response_returns_validated_human_review_result() -> None:
    """A valid documented response can be rendered without guessing fields."""
    result = validate_model_response(_valid_response())

    assert result.score == pytest.approx(0.91)
    assert result.review_recommended is True
    assert result.review_threshold == pytest.approx(0.8)
    assert result.model_version == "phase10-rf-v1"


def test_api_url_uses_environment_override_or_safe_default() -> None:
    """The client endpoint is configurable without hard-coding a deployment address."""
    assert get_api_url({}) == DEFAULT_FRAUD_API_URL
    assert get_api_url({"FRAUD_API_URL": "https://review.example/predict"}) == (
        "https://review.example/predict"
    )
    with pytest.raises(InputValidationError, match="HTTP"):
        get_api_url({"FRAUD_API_URL": "file:///model"})


def test_request_prediction_posts_only_validated_source_fields() -> None:
    """The standard-library HTTP client sends a compact JSON POST and validates its reply."""
    captured: dict[str, Any] = {}

    class FakeResponse:
        status = 200

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *arguments: Any) -> None:
            return None

        def getcode(self) -> int:
            return self.status

        def read(self) -> bytes:
            return json.dumps(_valid_response()).encode("utf-8")

    def fake_opener(request: Any, *, timeout: float) -> FakeResponse:
        captured["url"] = request.full_url
        captured["method"] = request.get_method()
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return FakeResponse()

    result = request_prediction(
        _valid_payload(), "http://127.0.0.1:8000/predict", opener=fake_opener
    )

    assert result.review_recommended is True
    assert captured["url"] == "http://127.0.0.1:8000/predict"
    assert captured["method"] == "POST"
    assert tuple(captured["payload"]) == SOURCE_FIELD_NAMES
    assert "Class" not in captured["payload"]

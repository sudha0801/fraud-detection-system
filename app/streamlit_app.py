"""Human-review Streamlit client for the fraud-risk prediction API.

Run with ``streamlit run app/streamlit_app.py`` after starting the local API.
The UI deliberately accepts only current-transaction source fields. It never
collects the historical ``Class`` label and presents every model output as a
recommendation for a human reviewer, not an automated decision.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

DEFAULT_FRAUD_API_URL = "http://127.0.0.1:8000/predict"
REQUEST_TIMEOUT_SECONDS = 10.0
SOURCE_FIELD_NAMES = ("Time", *(f"V{number}" for number in range(1, 29)), "Amount")


class InputValidationError(ValueError):
    """Raised when a transaction payload violates the scoring input contract."""


class ApiRequestError(RuntimeError):
    """Raised when the prediction API cannot complete a valid request."""


class ModelResponseValidationError(ValueError):
    """Raised when an API response does not meet the documented response contract."""


@dataclass(frozen=True)
class PredictionResult:
    """Validated model output for display as a human-review recommendation."""

    score: float
    review_recommended: bool
    review_threshold: float
    model_version: str
    message: str


def get_api_url(environ: Mapping[str, str] | None = None) -> str:
    """Return the configured HTTP(S) prediction endpoint without storing secrets in the UI."""
    environment = os.environ if environ is None else environ
    configured_url = environment.get("FRAUD_API_URL", DEFAULT_FRAUD_API_URL).strip()
    api_url = configured_url or DEFAULT_FRAUD_API_URL
    parsed = urlparse(api_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise InputValidationError("FRAUD_API_URL must be an absolute HTTP(S) URL.")
    if parsed.username or parsed.password:
        raise InputValidationError("FRAUD_API_URL must not include credentials.")
    return api_url


def _finite_number(field_name: str, value: Any) -> float:
    """Coerce one numeric input while rejecting booleans and non-finite values."""
    if isinstance(value, bool):
        raise InputValidationError(f"{field_name} must be a finite number, not a boolean.")
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as error:
        raise InputValidationError(f"{field_name} must be a finite number.") from error
    if not math.isfinite(numeric_value):
        raise InputValidationError(f"{field_name} must be finite.")
    return numeric_value


def validate_transaction_payload(payload: Mapping[str, Any]) -> dict[str, float]:
    """Validate and canonicalise exactly the source fields used at prediction time.

    ``Class`` is a historical training/evaluation label. It is explicitly
    rejected, alongside every other unrecognised field, so the app cannot send
    target data or silently expand the API's input surface.
    """
    payload_keys = set(payload)
    if "Class" in payload_keys:
        raise InputValidationError("Class is a historical label and is never accepted for scoring.")

    expected_keys = set(SOURCE_FIELD_NAMES)
    missing = [field_name for field_name in SOURCE_FIELD_NAMES if field_name not in payload_keys]
    unexpected = sorted(str(field_name) for field_name in payload_keys - expected_keys)
    if missing or unexpected:
        details: list[str] = []
        if missing:
            details.append(f"missing fields: {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected fields: {', '.join(unexpected)}")
        raise InputValidationError("Invalid transaction fields (" + "; ".join(details) + ").")

    validated = {
        field_name: _finite_number(field_name, payload[field_name])
        for field_name in SOURCE_FIELD_NAMES
    }
    if validated["Time"] < 0:
        raise InputValidationError("Time must be non-negative elapsed seconds.")
    if validated["Amount"] < 0:
        raise InputValidationError("Amount must be non-negative.")
    return validated


def _probability(field_name: str, value: Any) -> float:
    """Validate a finite probability-like response value in the inclusive unit interval."""
    try:
        numeric_value = _finite_number(field_name, value)
    except InputValidationError as error:
        raise ModelResponseValidationError(str(error)) from error
    if not 0.0 <= numeric_value <= 1.0:
        raise ModelResponseValidationError(f"{field_name} must be between 0 and 1.")
    return numeric_value


def validate_model_response(response: Mapping[str, Any]) -> PredictionResult:
    """Validate the fixed prediction API response contract before showing any result."""
    required_fields = {
        "score",
        "review_recommended",
        "review_threshold",
        "model_version",
        "message",
    }
    missing = sorted(required_fields - set(response))
    if missing:
        raise ModelResponseValidationError(
            "Model response is missing required fields: " + ", ".join(missing) + "."
        )

    score = _probability("score", response["score"])
    review_threshold = _probability("review_threshold", response["review_threshold"])
    review_recommended = response["review_recommended"]
    if not isinstance(review_recommended, bool):
        raise ModelResponseValidationError("review_recommended must be a boolean.")
    model_version = response["model_version"]
    if not isinstance(model_version, str) or not model_version.strip():
        raise ModelResponseValidationError("model_version must be a non-empty string.")
    message = response["message"]
    if not isinstance(message, str) or not message.strip():
        raise ModelResponseValidationError("message must be a non-empty string.")
    return PredictionResult(
        score=score,
        review_recommended=review_recommended,
        review_threshold=review_threshold,
        model_version=model_version.strip(),
        message=message.strip(),
    )


def request_prediction(
    payload: Mapping[str, Any],
    api_url: str,
    *,
    timeout_seconds: float = REQUEST_TIMEOUT_SECONDS,
    opener: Callable[..., Any] | None = None,
) -> PredictionResult:
    """POST a validated transaction to the API using only the Python standard library."""
    validated_payload = validate_transaction_payload(payload)
    endpoint = get_api_url({"FRAUD_API_URL": api_url})
    if timeout_seconds <= 0:
        raise InputValidationError("timeout_seconds must be greater than zero.")

    request = Request(
        endpoint,
        data=json.dumps(validated_payload, separators=(",", ":")).encode("utf-8"),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST",
    )
    open_request = urlopen if opener is None else opener
    try:
        with open_request(request, timeout=timeout_seconds) as response:
            status_code = getattr(response, "status", None)
            if status_code is None:
                status_code = response.getcode()
            response_body = response.read()
    except HTTPError as error:
        raise ApiRequestError(f"Prediction API returned HTTP {error.code}.") from error
    except URLError as error:
        raise ApiRequestError("Prediction API could not be reached.") from error
    except OSError as error:
        raise ApiRequestError("Prediction API request failed.") from error

    if not isinstance(status_code, int) or isinstance(status_code, bool):
        raise ApiRequestError("Prediction API returned an invalid HTTP status.")
    if not 200 <= status_code < 300:
        raise ApiRequestError(f"Prediction API returned unexpected HTTP status {status_code}.")
    try:
        decoded_response = json.loads(response_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ModelResponseValidationError("Prediction API returned invalid JSON.") from error
    if not isinstance(decoded_response, Mapping):
        raise ModelResponseValidationError("Prediction API response must be a JSON object.")
    return validate_model_response(decoded_response)


def _streamlit_module() -> Any:
    """Import Streamlit only when the web interface is launched, keeping helpers testable."""
    try:
        import streamlit as st
    except ModuleNotFoundError as error:  # pragma: no cover - depends on local optional install.
        raise RuntimeError(
            "Streamlit is not installed. Install the project's app dependency before launching it."
        ) from error
    return st


def _render_prediction_result(st: Any, result: PredictionResult) -> None:
    """Render an API result without describing it as a final fraud decision."""
    st.subheader("Human-review recommendation")
    score_column, threshold_column = st.columns(2)
    score_column.metric("Fraud-risk score", f"{result.score:.2%}")
    threshold_column.metric("Review threshold", f"{result.review_threshold:.2%}")
    if result.review_recommended:
        st.warning("Human review is recommended before taking any action.")
    else:
        st.info("The model does not recommend review at this threshold.")
    st.caption(f"Model version: {result.model_version}")
    st.write(result.message)
    st.warning(
        "This is decision support only. It is not an automated approval, decline, block, or "
        "fraud determination; a qualified human reviewer remains responsible for the outcome."
    )


def main() -> None:
    """Run the Streamlit form without accessing training, validation, or test data."""
    st = _streamlit_module()
    st.set_page_config(page_title="Fraud-risk review support", layout="wide")
    st.title("Fraud-risk review support")
    st.caption(
        "Send one current transaction to the local prediction API for review prioritisation."
    )
    st.warning(
        "This tool recommends whether a transaction merits human review. It does not make an "
        "automated fraud decision or take action on a transaction."
    )
    try:
        api_url = get_api_url()
    except InputValidationError as error:
        st.error(f"Configuration error: {error}")
        return
    st.sidebar.caption(f"Prediction API: {api_url}")
    st.sidebar.caption(
        "Set FRAUD_API_URL to point the client at another approved HTTP(S) endpoint."
    )

    with st.form("transaction_scoring_form"):
        st.subheader("Current transaction fields")
        st.caption(
            "Enter source values from the current transaction. The historical Class label is "
            "intentionally not collected."
        )
        summary_column, amount_column = st.columns(2)
        time_value = summary_column.number_input(
            "Time", min_value=0.0, value=0.0, step=1.0, help="Elapsed seconds for this record."
        )
        amount_value = amount_column.number_input(
            "Amount", min_value=0.0, value=0.0, step=0.01, help="Non-negative transaction amount."
        )
        st.caption("Anonymised source components V1-V28")
        component_columns = st.columns(4)
        component_values: dict[str, float] = {}
        for component_number in range(1, 29):
            field_name = f"V{component_number}"
            with component_columns[(component_number - 1) % len(component_columns)]:
                component_values[field_name] = st.number_input(field_name, value=0.0, step=0.01)
        submitted = st.form_submit_button("Request human-review recommendation")

    if not submitted:
        return
    payload: dict[str, Any] = {"Time": time_value, **component_values, "Amount": amount_value}
    try:
        with st.spinner("Requesting model score..."):
            result = request_prediction(payload, api_url)
    except (InputValidationError, ApiRequestError, ModelResponseValidationError) as error:
        st.error(f"No recommendation was produced: {error}")
        return
    _render_prediction_result(st, result)


if __name__ == "__main__":
    main()

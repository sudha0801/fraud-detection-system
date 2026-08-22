"""FastAPI service for the verified Phase 10 fraud-risk review model."""

from __future__ import annotations

import logging
import os
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request, status

from fraud_detection.serving.model_service import (
    FraudRiskModelService,
    ModelArtifactError,
    PredictionInputError,
    get_default_model_service,
)
from fraud_detection.serving.schemas import (
    HealthResponse,
    ModelMetadataResponse,
    PredictionResponse,
    TransactionRequest,
)

LOGGER = logging.getLogger("fraud_detection.api")


def _configure_application_logger() -> None:
    """Enable the privacy-safe application event log at the configured severity."""
    configured_level = os.environ.get("FRAUD_LOG_LEVEL", "INFO").upper()
    level = logging.getLevelNamesMapping().get(configured_level, logging.INFO)
    LOGGER.setLevel(level)
    if not LOGGER.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
        LOGGER.addHandler(handler)
    LOGGER.propagate = False


def _service_from_request(request: Request) -> FraudRiskModelService:
    """Return the injected test service or lazily load the verified production service."""
    injected_service = getattr(request.app.state, "model_service", None)
    if injected_service is not None:
        return injected_service
    try:
        service = get_default_model_service()
    except ModelArtifactError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The selected model artifact is unavailable or failed integrity verification.",
        ) from error
    request.app.state.model_service = service
    return service


ModelServiceDependency = Annotated[FraudRiskModelService, Depends(_service_from_request)]


def create_app(model_service: FraudRiskModelService | None = None) -> FastAPI:
    """Create the local review API without loading transaction data or test partitions."""
    _configure_application_logger()
    app = FastAPI(
        title="Fraud Risk Review API",
        version="0.1.0",
        description=(
            "Scores one current transaction with the finalized model and returns a human-review "
            "recommendation. It must not be used to automate adverse decisions."
        ),
    )
    if model_service is not None:
        app.state.model_service = model_service

    @app.get("/health", response_model=HealthResponse, tags=["operations"])
    def health(service: ModelServiceDependency) -> HealthResponse:
        """Confirm that the selected verified model can be loaded for serving."""
        return HealthResponse(
            status="ok",
            model_version=service.model_version,
            review_threshold=service.review_threshold,
        )

    @app.get("/metadata", response_model=ModelMetadataResponse, tags=["operations"])
    def metadata(service: ModelServiceDependency) -> ModelMetadataResponse:
        """Expose the non-sensitive selected-model serving contract."""
        return ModelMetadataResponse(**service.metadata())

    @app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
    def predict(
        transaction: TransactionRequest, service: ModelServiceDependency
    ) -> PredictionResponse:
        """Score an unlabelled transaction and return a human-review recommendation."""
        request_id = str(uuid4())
        try:
            result = service.predict(transaction.source_record())
        except PredictionInputError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)
            ) from error
        except ModelArtifactError as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The selected model artifact cannot generate a valid score.",
            ) from error
        LOGGER.info(
            "prediction_completed request_id=%s model_version=%s review_recommended=%s score=%.6f",
            request_id,
            result.model_version,
            result.review_recommended,
            result.score,
        )
        return PredictionResponse(
            request_id=request_id,
            model_version=result.model_version,
            score=result.score,
            review_recommended=result.review_recommended,
            review_threshold=result.review_threshold,
            message=result.message,
        )

    return app


app = create_app()

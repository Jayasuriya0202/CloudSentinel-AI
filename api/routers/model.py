"""Model metadata and evaluation metrics router."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from api.schemas import ModelInfoResponse, ModelMetricsResponse
from api.services.inference import DualEngineInferenceService

router = APIRouter(prefix="/api/v1/model", tags=["Model"])


def get_inference_service(request: Request) -> DualEngineInferenceService:
    service: DualEngineInferenceService | None = getattr(
        request.app.state, "inference_service", None
    )
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifacts are not loaded.",
        )
    return service


@router.get(
    "/info",
    response_model=ModelInfoResponse,
    summary="Model schema, hyperparameters, thresholds, and disclaimers",
)
def model_info(
    service: DualEngineInferenceService = Depends(get_inference_service),
) -> ModelInfoResponse:
    return service.get_model_info()


@router.get(
    "/metrics",
    response_model=ModelMetricsResponse,
    summary="Validation and held-out test metrics for both engines",
)
def model_metrics(
    service: DualEngineInferenceService = Depends(get_inference_service),
) -> ModelMetricsResponse:
    return service.get_model_metrics()


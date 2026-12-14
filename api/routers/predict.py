"""Anomaly detection inference router."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api.routers.model import get_inference_service
from api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    SinglePredictRequest,
    SinglePredictResponse,
)
from api.services.inference import DualEngineInferenceService

router = APIRouter(prefix="/api/v1", tags=["Inference"])


@router.post(
    "/predict",
    response_model=SinglePredictResponse,
    summary="Score a single telemetry observation using 14 prior context observations",
)
def predict_single(
    payload: SinglePredictRequest,
    service: DualEngineInferenceService = Depends(get_inference_service),
) -> SinglePredictResponse:
    return service.predict_single(payload)


@router.post(
    "/predict/batch",
    response_model=BatchPredictResponse,
    summary="Score a chronological batch of telemetry observations",
)
def predict_batch(
    payload: BatchPredictRequest,
    service: DualEngineInferenceService = Depends(get_inference_service),
) -> BatchPredictResponse:
    return service.predict_batch(payload)


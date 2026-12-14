"""Health check router."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response, status

from api.schemas import HealthResponse
from api.services.inference import DualEngineInferenceService

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health and artifact readiness",
)
def health_check(request: Request, response: Response) -> HealthResponse:
    service: DualEngineInferenceService | None = getattr(
        request.app.state, "inference_service", None
    )
    if service is None:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(
            status="degraded",
            artifacts_loaded=False,
            model_name=None,
            model_version=None,
            engines=[],
            uptime_seconds=0.0,
        )

    return HealthResponse(
        status="ok",
        artifacts_loaded=True,
        model_name=service.model_name,
        model_version=service.model_version,
        engines=["isolation_forest", "zscore_baseline"],
        uptime_seconds=service.uptime_seconds,
    )


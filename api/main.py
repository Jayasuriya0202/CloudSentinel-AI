"""FastAPI application entry point for CloudSentinel AI."""

from __future__ import annotations

from contextlib import asynccontextmanager
import sys
import time
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from api.config import ApiSettings
from api.logging_config import configure_logging, get_logger
from api.routers import health, model, predict
from api.services.inference import BatchLimitExceededError, DualEngineInferenceService
from cloudsentinel.models.predictor import InferenceValidationError


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    """Create and configure the CloudSentinel AI FastAPI application."""
    cfg = settings or ApiSettings.from_env()
    configure_logging(cfg.log_level)
    logger = get_logger("cloudsentinel.api.app")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = cfg
        app.state.inference_service = DualEngineInferenceService.from_settings(cfg)
        logger.info(
            "CloudSentinel AI API startup complete",
            extra={"event": "startup_complete"},
        )
        yield
        app.state.inference_service = None
        logger.info("CloudSentinel AI API shutdown", extra={"event": "shutdown"})

    app = FastAPI(
        title=cfg.title,
        description=cfg.description,
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.info(
            "HTTP request processed",
            extra={
                "event": "http_request",
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    @app.exception_handler(BatchLimitExceededError)
    async def batch_limit_handler(
        request: Request, exc: BatchLimitExceededError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            content={"error": "batch_limit_exceeded", "detail": str(exc)},
        )

    @app.exception_handler(InferenceValidationError)
    async def inference_validation_handler(
        request: Request, exc: InferenceValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"error": "inference_validation_error", "detail": str(exc)},
        )

    @app.exception_handler(RequestValidationError)
    async def request_validation_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={
                "error": "request_validation_error",
                "detail": jsonable_encoder(exc.errors()),
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled API exception", extra={"event": "unhandled_exception"})
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "internal_server_error",
                "detail": "An unexpected internal error occurred.",
            },
        )

    app.include_router(health.router)
    app.include_router(model.router)
    app.include_router(predict.router)
    return app


app = create_app()


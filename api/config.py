"""Environment-driven configuration for the CloudSentinel AI FastAPI service."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_origins(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return (
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        )
    origins = tuple(item.strip() for item in raw.split(",") if item.strip())
    if "*" in origins:
        raise ValueError("Wildcard '*' is disallowed in CORS_ALLOWED_ORIGINS.")
    return origins


@dataclass(frozen=True)
class ApiSettings:
    """Runtime settings for the FastAPI monitoring and inference service."""

    title: str = "CloudSentinel AI Inference API"
    description: str = (
        "Unsupervised infrastructure telemetry anomaly detection API exposing "
        "Isolation Forest and Z-Score Baseline engines independently."
    )
    app_env: str = "development"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000
    max_batch_size: int = 1000
    cors_allowed_origins: tuple[str, ...] = (
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    )
    pipeline_path: Path = PROJECT_ROOT / "artifacts" / "models" / "isolation_forest_pipeline.joblib"
    baseline_path: Path = PROJECT_ROOT / "artifacts" / "models" / "baseline_threshold.joblib"
    metadata_path: Path = PROJECT_ROOT / "artifacts" / "models" / "model_metadata.json"

    @classmethod
    def from_env(cls) -> ApiSettings:
        """Load API settings from environment variables with safe local defaults."""
        max_batch = int(os.getenv("API_MAX_BATCH_SIZE", "1000"))
        if max_batch < 1:
            raise ValueError("API_MAX_BATCH_SIZE must be >= 1.")

        return cls(
            app_env=os.getenv("APP_ENV", "development"),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            host=os.getenv("API_HOST", "0.0.0.0"),
            port=int(os.getenv("API_PORT", "8000")),
            max_batch_size=max_batch,
            cors_allowed_origins=_parse_origins(os.getenv("CORS_ALLOWED_ORIGINS")),
            pipeline_path=Path(
                os.getenv(
                    "MODEL_ARTIFACT_PATH",
                    str(PROJECT_ROOT / "artifacts" / "models" / "isolation_forest_pipeline.joblib"),
                )
            ),
            baseline_path=Path(
                os.getenv(
                    "BASELINE_ARTIFACT_PATH",
                    str(PROJECT_ROOT / "artifacts" / "models" / "baseline_threshold.joblib"),
                )
            ),
            metadata_path=Path(
                os.getenv(
                    "MODEL_METADATA_PATH",
                    str(PROJECT_ROOT / "artifacts" / "models" / "model_metadata.json"),
                )
            ),
        )


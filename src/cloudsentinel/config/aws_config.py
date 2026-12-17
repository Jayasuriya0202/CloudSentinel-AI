"""AWS configuration using the standard boto3 credential provider chain."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Literal

import boto3
from botocore.config import Config as BotocoreConfig

TelemetryMode = Literal["mock", "aws"]


@dataclass(frozen=True)
class AwsTelemetryConfig:
    """Configuration for CloudWatch telemetry collection and local mock mode."""

    telemetry_mode: TelemetryMode = "mock"
    aws_region: str = "us-east-1"
    aws_profile: str | None = None
    ec2_namespace: str = "AWS/EC2"
    agent_namespace: str = "CWAgent"
    app_namespace: str = "CloudSentinel/Application"
    period_seconds: int = 60
    history_minutes: int = 20
    ingestion_delay_seconds: int = 120
    min_consecutive_observations: int = 15
    disk_path: str = "/"
    disk_fstype: str = "ext4"
    app_service_name: str | None = None
    max_retries: int = 3
    connect_timeout_seconds: int = 5
    read_timeout_seconds: int = 15

    def __post_init__(self) -> None:
        if self.telemetry_mode not in ("mock", "aws"):
            raise ValueError(f"TELEMETRY_MODE must be 'mock' or 'aws', got {self.telemetry_mode!r}.")
        if self.period_seconds != 60:
            raise ValueError(
                "period_seconds must be 60 to match the 1-minute Phase 3 feature pipeline."
            )
        if self.min_consecutive_observations < 15:
            raise ValueError("min_consecutive_observations must be at least 15.")
        if self.history_minutes < self.min_consecutive_observations:
            raise ValueError(
                "history_minutes must be >= min_consecutive_observations "
                f"({self.min_consecutive_observations})."
            )
        if self.ingestion_delay_seconds < 0:
            raise ValueError("ingestion_delay_seconds must be >= 0.")
        if not self.aws_region.strip():
            raise ValueError("aws_region cannot be empty.")

    @classmethod
    def from_env(cls) -> AwsTelemetryConfig:
        """Load AWS telemetry settings from environment variables without static credentials."""
        raw_mode = os.getenv("TELEMETRY_MODE", "mock").strip().lower()
        mode: TelemetryMode = "aws" if raw_mode == "aws" else ("mock" if raw_mode == "mock" else raw_mode)  # type: ignore[assignment]
        profile = os.getenv("AWS_PROFILE", "").strip() or None
        app_service = os.getenv("CLOUDWATCH_APP_SERVICE_NAME", "").strip() or None

        return cls(
            telemetry_mode=mode,
            aws_region=os.getenv("AWS_REGION", "us-east-1").strip(),
            aws_profile=profile,
            ec2_namespace=os.getenv("CLOUDWATCH_EC2_NAMESPACE", "AWS/EC2").strip(),
            agent_namespace=os.getenv("CLOUDWATCH_AGENT_NAMESPACE", "CWAgent").strip(),
            app_namespace=os.getenv(
                "CLOUDWATCH_APP_NAMESPACE", "CloudSentinel/Application"
            ).strip(),
            period_seconds=int(os.getenv("CLOUDWATCH_PERIOD_SECONDS", "60")),
            history_minutes=int(os.getenv("CLOUDWATCH_HISTORY_MINUTES", "20")),
            ingestion_delay_seconds=int(
                os.getenv("CLOUDWATCH_INGESTION_DELAY_SECONDS", "120")
            ),
            min_consecutive_observations=int(
                os.getenv("CLOUDWATCH_MIN_CONSECUTIVE_OBS", "15")
            ),
            disk_path=os.getenv("CLOUDWATCH_DISK_PATH", "/").strip(),
            disk_fstype=os.getenv("CLOUDWATCH_DISK_FSTYPE", "ext4").strip(),
            app_service_name=app_service,
            max_retries=int(os.getenv("AWS_MAX_RETRIES", "3")),
            connect_timeout_seconds=int(os.getenv("AWS_CONNECT_TIMEOUT_SECONDS", "5")),
            read_timeout_seconds=int(os.getenv("AWS_READ_TIMEOUT_SECONDS", "15")),
        )

    def build_botocore_config(self) -> BotocoreConfig:
        """Create Botocore retry and timeout configuration."""
        return BotocoreConfig(
            region_name=self.aws_region,
            connect_timeout=self.connect_timeout_seconds,
            read_timeout=self.read_timeout_seconds,
            retries={"max_attempts": self.max_retries, "mode": "standard"},
        )

    def build_boto3_session(self) -> boto3.session.Session:
        """Create a Boto3 session relying strictly on the standard AWS credential provider chain."""
        session_kwargs: dict[str, Any] = {"region_name": self.aws_region}
        if self.aws_profile:
            session_kwargs["profile_name"] = self.aws_profile
        return boto3.session.Session(**session_kwargs)

    def create_cloudwatch_client(self) -> Any:
        """Instantiate a CloudWatch client using the standard AWS credential provider chain."""
        session = self.build_boto3_session()
        return session.client("cloudwatch", config=self.build_botocore_config())

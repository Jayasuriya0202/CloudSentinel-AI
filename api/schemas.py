"""Pydantic v2 request and response schemas for the CloudSentinel AI API."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _build_sample_history() -> list[dict[str, Any]]:
    return [
        {
            "timestamp": f"2026-01-07T10:{minute:02d}:00Z",
            "instance_id": "i-0cs00000000000001",
            "cpu_utilization_pct": 34.5 + (minute % 4) * 1.1,
            "memory_utilization_pct": 48.2 + (minute % 3) * 0.6,
            "disk_utilization_pct": 42.1,
            "network_in_mbps": 29.4 + (minute % 5) * 1.2,
            "network_out_mbps": 39.1 + (minute % 5) * 1.5,
            "response_latency_ms": 28.0 + (minute % 3) * 1.4,
            "error_rate_pct": 0.22,
            "request_count": 390 + minute * 3,
        }
        for minute in range(14)
    ]


_SAMPLE_RECORD: dict[str, Any] = {
    "timestamp": "2026-01-07T10:14:00Z",
    "instance_id": "i-0cs00000000000001",
    "cpu_utilization_pct": 96.4,
    "memory_utilization_pct": 54.1,
    "disk_utilization_pct": 42.2,
    "network_in_mbps": 33.8,
    "network_out_mbps": 44.6,
    "response_latency_ms": 285.0,
    "error_rate_pct": 4.9,
    "request_count": 370,
}


class TelemetryRecord(BaseModel):
    """Single UTC-timestamped EC2 infrastructure telemetry observation."""

    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    instance_id: str = Field(min_length=1, max_length=64)
    cpu_utilization_pct: float = Field(ge=0.0, le=100.0)
    memory_utilization_pct: float = Field(ge=0.0, le=100.0)
    disk_utilization_pct: float = Field(ge=0.0, le=100.0)
    network_in_mbps: float = Field(ge=0.0)
    network_out_mbps: float = Field(ge=0.0)
    response_latency_ms: float = Field(ge=0.0)
    error_rate_pct: float = Field(ge=0.0, le=100.0)
    request_count: int = Field(ge=0)

    @field_validator("timestamp")
    @classmethod
    def validate_utc_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware (e.g., UTC ISO-8601 ending in 'Z').")
        return value.astimezone(timezone.utc)

    @field_validator("instance_id")
    @classmethod
    def validate_instance_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("instance_id cannot be blank.")
        return stripped

    @field_validator(
        "cpu_utilization_pct",
        "memory_utilization_pct",
        "disk_utilization_pct",
        "network_in_mbps",
        "network_out_mbps",
        "response_latency_ms",
        "error_rate_pct",
    )
    @classmethod
    def validate_finite_float(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Metric value must be finite.")
        return value


def _validate_per_instance_chronology(
    records: list[TelemetryRecord], *, label: str = "records"
) -> None:
    """Ensure timestamps per instance appear in strictly increasing chronological order."""
    last_seen: dict[str, datetime] = {}
    for idx, rec in enumerate(records):
        prev_ts = last_seen.get(rec.instance_id)
        if prev_ts is not None and rec.timestamp <= prev_ts:
            raise ValueError(
                f"{label} out of chronological order or duplicate timestamp at index {idx} "
                f"for instance '{rec.instance_id}': {rec.timestamp.isoformat()} <= {prev_ts.isoformat()}."
            )
        last_seen[rec.instance_id] = rec.timestamp


class SinglePredictRequest(BaseModel):
    """Single-record inference request requiring 14 prior chronological observations."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "record": _SAMPLE_RECORD,
                    "history": _build_sample_history(),
                    "top_k_contributors": 3,
                }
            ]
        },
    )

    record: TelemetryRecord
    history: list[TelemetryRecord] = Field(min_length=14)
    top_k_contributors: int = Field(default=3, ge=1, le=8)

    @model_validator(mode="after")
    def validate_history_consistency(self) -> SinglePredictRequest:
        target_inst = self.record.instance_id
        target_ts = self.record.timestamp

        for idx, item in enumerate(self.history):
            if item.instance_id != target_inst:
                raise ValueError(
                    f"history[{idx}].instance_id '{item.instance_id}' does not match "
                    f"record.instance_id '{target_inst}'."
                )
            if item.timestamp >= target_ts:
                raise ValueError(
                    f"history[{idx}].timestamp ({item.timestamp.isoformat()}) must strictly "
                    f"precede record.timestamp ({target_ts.isoformat()})."
                )

        _validate_per_instance_chronology(self.history, label="history")
        return self


class BatchPredictRequest(BaseModel):
    """Batch inference request with optional prior context and chronological validation."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "records": [*_build_sample_history(), _SAMPLE_RECORD],
                    "history": [],
                    "top_k_contributors": 3,
                }
            ]
        },
    )

    records: list[TelemetryRecord] = Field(min_length=1)
    history: list[TelemetryRecord] = Field(default_factory=list)
    top_k_contributors: int = Field(default=3, ge=1, le=8)

    @model_validator(mode="after")
    def validate_batch_chronology(self) -> BatchPredictRequest:
        _validate_per_instance_chronology(self.records, label="records")
        if self.history:
            _validate_per_instance_chronology(self.history, label="history")
            earliest_target: dict[str, datetime] = {}
            for rec in self.records:
                prev = earliest_target.get(rec.instance_id)
                if prev is None or rec.timestamp < prev:
                    earliest_target[rec.instance_id] = rec.timestamp
            for idx, hist_rec in enumerate(self.history):
                min_target_ts = earliest_target.get(hist_rec.instance_id)
                if min_target_ts is not None and hist_rec.timestamp >= min_target_ts:
                    raise ValueError(
                        f"history[{idx}] for '{hist_rec.instance_id}' must strictly precede "
                        f"earliest batch timestamp {min_target_ts.isoformat()}."
                    )
        return self


class ContributingMetricOut(BaseModel):
    metric: str
    value: float
    z_deviation: float


class EnginePredictionOut(BaseModel):
    anomaly_score: float
    threshold: float
    is_anomaly: bool
    severity: Literal["normal", "low", "medium", "high", "critical"]
    contributing_metrics: list[ContributingMetricOut]


AgreementStatus = Literal[
    "both_normal",
    "both_anomalous",
    "isolation_forest_only",
    "zscore_baseline_only",
]


class DualEnginePredictionItem(BaseModel):
    timestamp: str
    instance_id: str
    model_version: str
    isolation_forest: EnginePredictionOut
    zscore_baseline: EnginePredictionOut
    engines_agree: bool
    agreement_status: AgreementStatus


class SinglePredictResponse(DualEnginePredictionItem):
    disclaimer: str


class BatchPredictResponse(BaseModel):
    model_version: str
    total_records: int
    isolation_forest_anomaly_count: int
    zscore_baseline_anomaly_count: int
    agreement_count: int
    predictions: list[DualEnginePredictionItem]
    disclaimer: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    artifacts_loaded: bool
    model_name: str | None
    model_version: str | None
    engines: list[str]
    uptime_seconds: float


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    created_at_utc: str
    random_state: int
    required_history_records: int
    base_feature_columns: list[str]
    engineered_feature_count: int
    engineered_feature_columns: list[str]
    excluded_columns: list[str]
    hyperparameters: dict[str, Any]
    isolation_forest_threshold: float
    severity_thresholds: dict[str, float]
    zscore_baseline_threshold: float
    score_convention: str
    disclaimer: str


class ModelMetricsResponse(BaseModel):
    model_name: str
    model_version: str
    training_summary: dict[str, Any]
    isolation_forest: dict[str, Any]
    zscore_baseline: dict[str, Any]
    disclaimer: str


class ErrorResponse(BaseModel):
    error: str
    detail: Any


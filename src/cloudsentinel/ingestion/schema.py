"""Schema definitions and column contracts for CloudSentinel AI telemetry."""

from __future__ import annotations

from typing import Final

TELEMETRY_NUMERIC_COLUMNS: Final[tuple[str, ...]] = (
    "cpu_utilization_pct",
    "memory_utilization_pct",
    "disk_utilization_pct",
    "network_in_mbps",
    "network_out_mbps",
    "response_latency_ms",
    "error_rate_pct",
    "request_count",
)

# Model input features explicitly exclude identifiers, timestamps, and evaluation labels.
FEATURE_COLUMNS: Final[tuple[str, ...]] = TELEMETRY_NUMERIC_COLUMNS

METADATA_COLUMNS: Final[tuple[str, ...]] = (
    "timestamp",
    "instance_id",
)

EVALUATION_ONLY_COLUMNS: Final[tuple[str, ...]] = (
    "anomaly_label",
    "anomaly_type",
    "incident_id",
)

ALL_COLUMNS: Final[tuple[str, ...]] = (
    *METADATA_COLUMNS,
    *TELEMETRY_NUMERIC_COLUMNS,
    *EVALUATION_ONLY_COLUMNS,
)

ANOMALY_SCENARIOS: Final[tuple[str, ...]] = (
    "cpu_saturation",
    "memory_leak",
    "disk_exhaustion",
    "network_congestion",
    "application_degradation",
)

ALLOWED_ANOMALY_TYPES: Final[tuple[str, ...]] = ("normal", *ANOMALY_SCENARIOS)

# Physical bounds: (min_inclusive, max_inclusive_or_None)
METRIC_BOUNDS: Final[dict[str, tuple[float, float | None]]] = {
    "cpu_utilization_pct": (0.0, 100.0),
    "memory_utilization_pct": (0.0, 100.0),
    "disk_utilization_pct": (0.0, 100.0),
    "network_in_mbps": (0.0, None),
    "network_out_mbps": (0.0, None),
    "response_latency_ms": (0.0, None),
    "error_rate_pct": (0.0, 100.0),
    "request_count": (0.0, None),
}


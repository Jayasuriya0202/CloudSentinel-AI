"""CloudWatch metric specifications, source classification, and unit normalization."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from cloudsentinel.config.aws_config import AwsTelemetryConfig
from cloudsentinel.ingestion.schema import FEATURE_COLUMNS, METRIC_BOUNDS

MetricSourceCategory = Literal[
    "native_ec2",
    "cloudwatch_agent",
    "application_custom",
]


@dataclass(frozen=True)
class CloudWatchMetricSpec:
    """Mapping from a CloudWatch metric to a CloudSentinel ML feature column."""

    feature_name: str
    query_id: str
    source_category: MetricSourceCategory
    namespace: str
    metric_name: str
    statistic: Literal["Average", "Sum"]
    expected_unit: Literal["Percent", "Bytes", "Milliseconds", "Count"]
    required_dimensions: tuple[str, ...]
    aggregation_notes: str


def build_metric_specs(config: AwsTelemetryConfig) -> tuple[CloudWatchMetricSpec, ...]:
    """Build deterministic metric specifications separating native EC2, CWAgent, and app metrics."""
    app_dims: tuple[str, ...] = (
        ("InstanceId", "ServiceName") if config.app_service_name else ("InstanceId",)
    )
    specs = (
        CloudWatchMetricSpec(
            feature_name="cpu_utilization_pct",
            query_id="m_cpu",
            source_category="native_ec2",
            namespace=config.ec2_namespace,
            metric_name="CPUUtilization",
            statistic="Average",
            expected_unit="Percent",
            required_dimensions=("InstanceId",),
            aggregation_notes="Native AWS/EC2 hypervisor CPU percentage averaged over 60s.",
        ),
        CloudWatchMetricSpec(
            feature_name="memory_utilization_pct",
            query_id="m_mem",
            source_category="cloudwatch_agent",
            namespace=config.agent_namespace,
            metric_name="mem_used_percent",
            statistic="Average",
            expected_unit="Percent",
            required_dimensions=("InstanceId",),
            aggregation_notes="Requires CloudWatch Agent on EC2; averaged over 60s.",
        ),
        CloudWatchMetricSpec(
            feature_name="disk_utilization_pct",
            query_id="m_disk",
            source_category="cloudwatch_agent",
            namespace=config.agent_namespace,
            metric_name="disk_used_percent",
            statistic="Average",
            expected_unit="Percent",
            required_dimensions=("InstanceId", "path", "fstype"),
            aggregation_notes="Requires CloudWatch Agent disk plugin with path/fstype dimensions.",
        ),
        CloudWatchMetricSpec(
            feature_name="network_in_mbps",
            query_id="m_net_in",
            source_category="native_ec2",
            namespace=config.ec2_namespace,
            metric_name="NetworkIn",
            statistic="Sum",
            expected_unit="Bytes",
            required_dimensions=("InstanceId",),
            aggregation_notes="Native AWS/EC2 Bytes summed over 60s and converted to Mbps.",
        ),
        CloudWatchMetricSpec(
            feature_name="network_out_mbps",
            query_id="m_net_out",
            source_category="native_ec2",
            namespace=config.ec2_namespace,
            metric_name="NetworkOut",
            statistic="Sum",
            expected_unit="Bytes",
            required_dimensions=("InstanceId",),
            aggregation_notes="Native AWS/EC2 Bytes summed over 60s and converted to Mbps.",
        ),
        CloudWatchMetricSpec(
            feature_name="response_latency_ms",
            query_id="m_latency",
            source_category="application_custom",
            namespace=config.app_namespace,
            metric_name="ResponseLatencyMs",
            statistic="Average",
            expected_unit="Milliseconds",
            required_dimensions=app_dims,
            aggregation_notes=(
                "Application 1-minute mean latency (Average) matching Phase 2/3 schema; "
                "not tail percentile (p95/p99)."
            ),
        ),
        CloudWatchMetricSpec(
            feature_name="error_rate_pct",
            query_id="m_err",
            source_category="application_custom",
            namespace=config.app_namespace,
            metric_name="ErrorRatePercent",
            statistic="Average",
            expected_unit="Percent",
            required_dimensions=app_dims,
            aggregation_notes=(
                "Application 1-minute error percentage (Average of per-minute 5xx/error ratio). "
                "Assumes balanced sub-minute emission or pre-aggregated 1-minute ratio."
            ),
        ),
        CloudWatchMetricSpec(
            feature_name="request_count",
            query_id="m_req",
            source_category="application_custom",
            namespace=config.app_namespace,
            metric_name="RequestCount",
            statistic="Sum",
            expected_unit="Count",
            required_dimensions=app_dims,
            aggregation_notes="Application request count summed per 60s minute.",
        ),
    )

    if tuple(s.feature_name for s in specs) != FEATURE_COLUMNS:
        raise AssertionError("CloudWatch metric specs must match FEATURE_COLUMNS order exactly.")
    return specs


def build_metric_dimensions(
    spec: CloudWatchMetricSpec,
    instance_id: str,
    config: AwsTelemetryConfig,
) -> dict[str, str]:
    """Construct and validate CloudWatch dimensions for a metric specification."""
    if not instance_id.strip():
        raise ValueError("instance_id cannot be empty.")

    dims: dict[str, str] = {"InstanceId": instance_id.strip()}
    if spec.feature_name == "disk_utilization_pct":
        dims["path"] = config.disk_path
        dims["fstype"] = config.disk_fstype
    if spec.source_category == "application_custom" and config.app_service_name:
        dims["ServiceName"] = config.app_service_name

    validate_metric_dimensions(spec, dims)
    return dims


def validate_metric_dimensions(
    spec: CloudWatchMetricSpec, dimensions: dict[str, str]
) -> None:
    """Ensure all required CloudWatch dimensions for a metric are present and non-empty."""
    missing = [dim for dim in spec.required_dimensions if not str(dimensions.get(dim, "")).strip()]
    if missing:
        raise ValueError(
            f"Metric '{spec.metric_name}' ({spec.namespace}) missing required dimensions: {missing}"
        )


def normalize_metric_value(
    spec: CloudWatchMetricSpec,
    raw_value: float,
    period_seconds: int,
) -> float:
    """Convert raw CloudWatch unit/statistic to the Phase 2/3 ML schema and validate bounds."""
    if raw_value is None or not isinstance(raw_value, (int, float)):
        raise ValueError(f"Metric '{spec.metric_name}' received non-numeric value: {raw_value!r}")

    val = float(raw_value)
    if not math.isfinite(val):
        raise ValueError(f"Metric '{spec.metric_name}' received non-finite value: {raw_value!r}")

    if spec.expected_unit == "Bytes":
        # Convert Bytes summed over period_seconds to Megabits per second (decimal Mbps: 1e6 bits/s)
        converted = (val * 8.0) / (float(period_seconds) * 1_000_000.0)
    elif spec.feature_name == "request_count":
        if val < 0.0:
            raise ValueError(f"Metric '{spec.metric_name}' cannot be negative: {val}")
        converted = float(round(val))
    else:
        converted = val

    low, high = METRIC_BOUNDS[spec.feature_name]
    if converted < low:
        raise ValueError(
            f"Normalized metric '{spec.feature_name}' value {converted} is below {low}."
        )
    if high is not None and converted > high:
        raise ValueError(
            f"Normalized metric '{spec.feature_name}' value {converted} exceeds {high}."
        )
    return round(converted, 4)

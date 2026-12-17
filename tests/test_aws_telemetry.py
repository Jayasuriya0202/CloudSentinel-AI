"""Phase 5A unit and integration tests using mocked boto3/botocore CloudWatch responses."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import patch

from botocore.exceptions import ClientError, EndpointConnectionError, NoCredentialsError
import botocore.session
from botocore.stub import Stubber
import pandas as pd
import pytest

from cloudsentinel.config.aws_config import AwsTelemetryConfig
from cloudsentinel.config.model_config import ModelTrainingConfig
from cloudsentinel.ingestion.cloudwatch_collector import (
    CloudWatchTelemetryCollector,
    MissingMetricsError,
    TelemetryAuthError,
    TelemetryCollectionError,
    TelemetryThrottlingError,
    prepare_single_inference_inputs,
)
from cloudsentinel.ingestion.cloudwatch_metrics import (
    build_metric_dimensions,
    build_metric_specs,
    normalize_metric_value,
    validate_metric_dimensions,
)
from cloudsentinel.ingestion.schema import FEATURE_COLUMNS
from cloudsentinel.models.predictor import AnomalyPredictor


def _stub_metric_results(
    start_time: datetime,
    *,
    count: int = 16,
    step_seconds: int = 60,
    omit_metric: str | None = None,
    status_override: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    timestamps = [start_time + timedelta(seconds=step_seconds * i) for i in range(count)]
    series_values: dict[str, list[float]] = {
        "m_cpu": [35.0 + (i % 4) for i in range(count)],
        "m_mem": [48.0 + 0.1 * i for i in range(count)],
        "m_disk": [42.0 for _ in range(count)],
        # 300,000,000 bytes over 60s = (3e8 * 8) / 60e6 = 40.0 Mbps
        "m_net_in": [300_000_000.0 for _ in range(count)],
        "m_net_out": [450_000_000.0 for _ in range(count)],
        "m_latency": [30.0 + (i % 3) for i in range(count)],
        "m_err": [0.25 for _ in range(count)],
        "m_req": [420.0 + i for i in range(count)],
    }

    results: list[dict[str, Any]] = []
    for qid, vals in series_values.items():
        if qid == omit_metric:
            results.append(
                {
                    "Id": qid,
                    "Label": qid,
                    "Timestamps": [],
                    "Values": [],
                    "StatusCode": "Complete",
                }
            )
            continue
        results.append(
            {
                "Id": qid,
                "Label": qid,
                "Timestamps": list(timestamps),
                "Values": vals,
                "StatusCode": (status_override or {}).get(qid, "Complete"),
            }
        )
    return results


def test_aws_config_uses_standard_provider_chain_without_static_keys() -> None:
    cfg = AwsTelemetryConfig(telemetry_mode="aws", aws_region="us-west-2")
    with patch("cloudsentinel.config.aws_config.boto3.session.Session") as mock_session:
        cfg.create_cloudwatch_client()
        mock_session.assert_called_once_with(region_name="us-west-2")
        _, client_kwargs = mock_session.return_value.client.call_args
        assert "aws_access_key_id" not in client_kwargs
        assert "aws_secret_access_key" not in client_kwargs


def test_metric_source_classification_dimensions_and_unit_conversion() -> None:
    cfg = AwsTelemetryConfig(telemetry_mode="mock", disk_path="/", disk_fstype="ext4")
    specs = {s.feature_name: s for s in build_metric_specs(cfg)}

    assert specs["cpu_utilization_pct"].source_category == "native_ec2"
    assert specs["cpu_utilization_pct"].statistic == "Average"
    assert specs["network_in_mbps"].source_category == "native_ec2"
    assert specs["network_in_mbps"].statistic == "Sum"
    assert specs["memory_utilization_pct"].source_category == "cloudwatch_agent"
    assert specs["disk_utilization_pct"].source_category == "cloudwatch_agent"
    assert specs["request_count"].source_category == "application_custom"
    assert specs["request_count"].statistic == "Sum"

    # Network Bytes -> Mbps conversion over 60s
    mbps = normalize_metric_value(specs["network_in_mbps"], 300_000_000.0, 60)
    assert mbps == pytest.approx(40.0)

    # Dimension validation
    disk_dims = build_metric_dimensions(specs["disk_utilization_pct"], "i-0abc123", cfg)
    assert disk_dims == {"InstanceId": "i-0abc123", "path": "/", "fstype": "ext4"}
    with pytest.raises(ValueError, match="missing required dimensions"):
        validate_metric_dimensions(specs["disk_utilization_pct"], {"InstanceId": "i-0abc123"})


def test_mock_telemetry_mode_default_and_inference_compatibility() -> None:
    """Default mock mode must run without AWS calls and feed existing AnomalyPredictor cleanly."""
    with patch("cloudsentinel.config.aws_config.boto3.session.Session") as mock_session:
        cfg = AwsTelemetryConfig.from_env()
        assert cfg.telemetry_mode == "mock"

        collector = CloudWatchTelemetryCollector(cfg, mock_scenario="cpu_saturation")
        result = collector.collect_instance_telemetry("i-0cs00000000000001")
        mock_session.assert_not_called()

    assert result.source_mode == "mock"
    assert result.observation_count == 20
    assert list(result.telemetry_df.columns) == ["timestamp", "instance_id", *FEATURE_COLUMNS]
    assert result.telemetry_df["timestamp"].is_monotonic_increasing

    model_cfg = ModelTrainingConfig()
    predictor = AnomalyPredictor.from_artifacts(model_cfg.pipeline_path, model_cfg.metadata_path)
    latest_record, history_df = prepare_single_inference_inputs(
        result, required_history_records=predictor.required_history_records
    )
    assert len(history_df) == 14
    pred = predictor.predict_single(latest_record, history_df)
    assert pred.instance_id == "i-0cs00000000000001"
    assert pred.is_anomaly is True


def test_stubbed_cloudwatch_pagination_and_normalization() -> None:
    """Stubbed botocore CloudWatch client handles NextToken pagination and unit conversions."""
    cfg = AwsTelemetryConfig(telemetry_mode="aws", history_minutes=20)
    cw_client = botocore.session.get_session().create_client(
        "cloudwatch", region_name="us-east-1"
    )
    stubber = Stubber(cw_client)

    end_ts = datetime(2026, 1, 7, 12, 20, tzinfo=timezone.utc)
    start_ts = end_ts - timedelta(minutes=20)

    page1 = _stub_metric_results(start_ts, count=8)
    page2 = _stub_metric_results(start_ts + timedelta(minutes=8), count=8)

    stubber.add_response("get_metric_data", {"MetricDataResults": page1, "NextToken": "page-2"})
    stubber.add_response("get_metric_data", {"MetricDataResults": page2})

    with stubber:
        collector = CloudWatchTelemetryCollector(cfg, cloudwatch_client=cw_client)
        result = collector.collect_instance_telemetry("i-0stubbed0000001", end_time=end_ts)

    assert result.observation_count == 16
    assert (result.telemetry_df["network_in_mbps"] == 40.0).all()
    assert (result.telemetry_df["network_out_mbps"] == 60.0).all()
    assert pd.api.types.is_datetime64_any_dtype(result.telemetry_df["timestamp"])


def test_rejects_missing_metrics_partial_data_and_irregular_intervals() -> None:
    """Missing metrics, PartialData, duplicates, or 5-min intervals must raise MissingMetricsError."""
    cfg = AwsTelemetryConfig(telemetry_mode="aws", history_minutes=20)
    end_ts = datetime(2026, 1, 7, 12, 20, tzinfo=timezone.utc)
    start_ts = end_ts - timedelta(minutes=20)

    # 1. Missing CWAgent memory metric (must NOT impute 0.0)
    cw_missing = botocore.session.get_session().create_client("cloudwatch", region_name="us-east-1")
    with Stubber(cw_missing) as stub:
        stub.add_response(
            "get_metric_data",
            {"MetricDataResults": _stub_metric_results(start_ts, count=16, omit_metric="m_mem")},
        )
        collector = CloudWatchTelemetryCollector(cfg, cloudwatch_client=cw_missing)
        with pytest.raises(MissingMetricsError, match="mem_used_percent"):
            collector.collect_instance_telemetry("i-0missing01", end_time=end_ts)

    # 2. PartialData StatusCode
    cw_partial = botocore.session.get_session().create_client("cloudwatch", region_name="us-east-1")
    with Stubber(cw_partial) as stub:
        stub.add_response(
            "get_metric_data",
            {
                "MetricDataResults": _stub_metric_results(
                    start_ts, count=16, status_override={"m_cpu": "PartialData"}
                )
            },
        )
        collector = CloudWatchTelemetryCollector(cfg, cloudwatch_client=cw_partial)
        with pytest.raises(MissingMetricsError, match="PartialData"):
            collector.collect_instance_telemetry("i-0partial01", end_time=end_ts)

    # 3. Irregular 5-minute basic monitoring interval
    cw_5min = botocore.session.get_session().create_client("cloudwatch", region_name="us-east-1")
    with Stubber(cw_5min) as stub:
        stub.add_response(
            "get_metric_data",
            {"MetricDataResults": _stub_metric_results(start_ts, count=16, step_seconds=300)},
        )
        collector = CloudWatchTelemetryCollector(cfg, cloudwatch_client=cw_5min)
        with pytest.raises(MissingMetricsError, match="Irregular sampling intervals"):
            collector.collect_instance_telemetry("i-0basic5min", end_time=end_ts)

    # 4. Fewer than 15 consecutive observations
    cw_short = botocore.session.get_session().create_client("cloudwatch", region_name="us-east-1")
    with Stubber(cw_short) as stub:
        stub.add_response(
            "get_metric_data",
            {"MetricDataResults": _stub_metric_results(start_ts, count=14)},
        )
        collector = CloudWatchTelemetryCollector(cfg, cloudwatch_client=cw_short)
        with pytest.raises(MissingMetricsError, match="at least 15 consecutive"):
            collector.collect_instance_telemetry("i-0short01", end_time=end_ts)


def test_handles_aws_auth_throttling_and_network_errors() -> None:
    cfg = AwsTelemetryConfig(telemetry_mode="aws")

    class _FakeErrorClient:
        def __init__(self, exc: Exception) -> None:
            self.exc = exc

        def get_metric_data(self, **kwargs: Any) -> dict[str, Any]:
            raise self.exc

    # NoCredentialsError -> TelemetryAuthError
    c_nocred = CloudWatchTelemetryCollector(cfg, cloudwatch_client=_FakeErrorClient(NoCredentialsError()))
    with pytest.raises(TelemetryAuthError):
        c_nocred.collect_instance_telemetry("i-01")

    # AccessDeniedException -> TelemetryAuthError
    access_denied = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "Not authorized"}},
        "GetMetricData",
    )
    c_denied = CloudWatchTelemetryCollector(cfg, cloudwatch_client=_FakeErrorClient(access_denied))
    with pytest.raises(TelemetryAuthError, match="AccessDeniedException"):
        c_denied.collect_instance_telemetry("i-01")

    # ThrottlingException -> TelemetryThrottlingError
    throttled = ClientError(
        {"Error": {"Code": "ThrottlingException", "Message": "Rate exceeded"}},
        "GetMetricData",
    )
    c_throt = CloudWatchTelemetryCollector(cfg, cloudwatch_client=_FakeErrorClient(throttled))
    with pytest.raises(TelemetryThrottlingError, match="ThrottlingException"):
        c_throt.collect_instance_telemetry("i-01")

    # EndpointConnectionError -> TelemetryCollectionError
    conn_err = EndpointConnectionError(endpoint_url="https://monitoring.us-east-1.amazonaws.com")
    c_conn = CloudWatchTelemetryCollector(cfg, cloudwatch_client=_FakeErrorClient(conn_err))
    with pytest.raises(TelemetryCollectionError, match="Unable to reach"):
        c_conn.collect_instance_telemetry("i-01")

"""CloudWatch telemetry collector, strict alignment validator, and error handling."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    EndpointConnectionError,
    NoCredentialsError,
    PartialCredentialsError,
)
import pandas as pd

from cloudsentinel.config.aws_config import AwsTelemetryConfig
from cloudsentinel.ingestion.cloudwatch_metrics import (
    CloudWatchMetricSpec,
    build_metric_dimensions,
    build_metric_specs,
    normalize_metric_value,
)
from cloudsentinel.ingestion.mock_telemetry import MockCloudWatchClient
from cloudsentinel.ingestion.schema import FEATURE_COLUMNS, METADATA_COLUMNS

AUTH_ERROR_CODES = {
    "AccessDenied",
    "AccessDeniedException",
    "UnauthorizedOperation",
    "UnrecognizedClientException",
    "InvalidClientTokenId",
    "ExpiredToken",
    "ExpiredTokenException",
    "SignatureDoesNotMatch",
}

THROTTLING_ERROR_CODES = {
    "Throttling",
    "ThrottlingException",
    "LimitExceededException",
    "RequestLimitExceeded",
}

EXPERIMENTAL_AWS_NOTES: tuple[str, ...] = (
    "Predictions on live AWS telemetry are experimental until validated against labeled real-world operational incidents.",
    "Phase 3 Isolation Forest and Z-Score thresholds were calibrated on synthetic telemetry and must not be claimed as real-world accuracy.",
    "Native EC2 basic monitoring publishes at 5-minute intervals; 1-minute CloudWatch Detailed Monitoring (billable) and CWAgent/application metrics are required for exact schema compatibility.",
)


class TelemetryCollectionError(RuntimeError):
    """Base error for CloudWatch telemetry collection or validation failures."""


class TelemetryAuthError(TelemetryCollectionError):
    """Raised when AWS credentials are missing, incomplete, expired, or unauthorized."""


class TelemetryThrottlingError(TelemetryCollectionError):
    """Raised when CloudWatch API throttles or exceeds rate limits."""


class MissingMetricsError(TelemetryCollectionError):
    """Raised when required metrics, timestamps, or consecutive 1-minute observations are missing."""


@dataclass(frozen=True)
class TelemetryCollectionResult:
    """Validated CloudWatch telemetry collection bundle ready for causal feature engineering."""

    instance_id: str
    source_mode: Literal["mock", "aws"]
    telemetry_df: pd.DataFrame
    start_time_utc: datetime
    end_time_utc: datetime
    observation_count: int
    partial_data_queries: tuple[str, ...]
    compatibility_notes: tuple[str, ...] = EXPERIMENTAL_AWS_NOTES


def _translate_aws_exception(exc: Exception) -> TelemetryCollectionError:
    if isinstance(exc, (NoCredentialsError, PartialCredentialsError)):
        return TelemetryAuthError(
            "AWS credentials not found or incomplete in the standard credential provider chain."
        )
    if isinstance(exc, EndpointConnectionError):
        return TelemetryCollectionError(f"Unable to reach AWS CloudWatch endpoint: {exc}")
    if isinstance(exc, ClientError):
        error_info = exc.response.get("Error", {})
        code = str(error_info.get("Code", "Unknown"))
        msg = str(error_info.get("Message", str(exc)))
        if code in AUTH_ERROR_CODES:
            return TelemetryAuthError(f"AWS CloudWatch authorization failed ({code}): {msg}")
        if code in THROTTLING_ERROR_CODES:
            return TelemetryThrottlingError(f"AWS CloudWatch API throttled ({code}): {msg}")
        return TelemetryCollectionError(f"AWS CloudWatch ClientError ({code}): {msg}")
    if isinstance(exc, BotoCoreError):
        return TelemetryCollectionError(f"AWS BotoCore error during CloudWatch request: {exc}")
    return TelemetryCollectionError(str(exc))


class CloudWatchTelemetryCollector:
    """Collects, normalizes, and validates EC2, CWAgent, and application metrics."""

    def __init__(
        self,
        config: AwsTelemetryConfig | None = None,
        *,
        cloudwatch_client: Any | None = None,
        mock_scenario: Literal["normal", "cpu_saturation"] = "normal",
    ) -> None:
        self.config = config or AwsTelemetryConfig.from_env()
        self.specs = build_metric_specs(self.config)
        self._specs_by_id: dict[str, CloudWatchMetricSpec] = {
            spec.query_id: spec for spec in self.specs
        }

        if cloudwatch_client is not None:
            self._client = cloudwatch_client
        elif self.config.telemetry_mode == "mock":
            self._client = MockCloudWatchClient(
                scenario=mock_scenario,
                period_seconds=self.config.period_seconds,
            )
        else:
            self._client = self.config.create_cloudwatch_client()

    def compute_query_window(
        self, end_time: datetime | None = None
    ) -> tuple[datetime, datetime]:
        """Compute UTC [start_time, end_time) aligned to complete 1-minute CloudWatch buckets."""
        if end_time is None:
            raw_end = datetime.now(timezone.utc) - timedelta(
                seconds=self.config.ingestion_delay_seconds
            )
        else:
            if end_time.tzinfo is None or end_time.utcoffset() is None:
                raise ValueError("end_time must be timezone-aware (UTC).")
            raw_end = end_time.astimezone(timezone.utc)

        aligned_end = raw_end.replace(second=0, microsecond=0)
        aligned_start = aligned_end - timedelta(minutes=self.config.history_minutes)
        return aligned_start, aligned_end

    def build_get_metric_data_queries(self, instance_id: str) -> list[dict[str, Any]]:
        """Construct batched GetMetricData queries with validated dimensions."""
        queries: list[dict[str, Any]] = []
        for spec in self.specs:
            dims_map = build_metric_dimensions(spec, instance_id, self.config)
            queries.append(
                {
                    "Id": spec.query_id,
                    "MetricStat": {
                        "Metric": {
                            "Namespace": spec.namespace,
                            "MetricName": spec.metric_name,
                            "Dimensions": [
                                {"Name": k, "Value": v} for k, v in dims_map.items()
                            ],
                        },
                        "Period": self.config.period_seconds,
                        "Stat": spec.statistic,
                    },
                    "ReturnData": True,
                }
            )
        return queries

    def _fetch_paginated_metric_data(
        self,
        *,
        queries: list[dict[str, Any]],
        start_time: datetime,
        end_time: datetime,
        max_pages: int = 50,
    ) -> tuple[dict[str, list[tuple[pd.Timestamp, float]]], tuple[str, ...]]:
        """Execute paginated GetMetricData calls and collect normalized per-metric series."""
        series_map: dict[str, dict[pd.Timestamp, float]] = {
            spec.query_id: {} for spec in self.specs
        }
        partial_queries: set[str] = set()
        next_token: str | None = None

        for page in range(max_pages):
            request_kwargs: dict[str, Any] = {
                "MetricDataQueries": queries,
                "StartTime": start_time,
                "EndTime": end_time,
                "ScanBy": "TimestampAscending",
            }
            if next_token is not None:
                request_kwargs["NextToken"] = next_token

            try:
                response = self._client.get_metric_data(**request_kwargs)
            except Exception as exc:
                if isinstance(exc, TelemetryCollectionError):
                    raise
                raise _translate_aws_exception(exc) from exc

            for item in response.get("MetricDataResults", []):
                qid = str(item.get("Id", ""))
                spec = self._specs_by_id.get(qid)
                if spec is None:
                    continue

                status_code = str(item.get("StatusCode", "Complete"))
                if status_code == "InternalError":
                    raise TelemetryCollectionError(
                        f"CloudWatch returned InternalError for metric '{spec.metric_name}'."
                    )
                if status_code == "PartialData":
                    partial_queries.add(qid)

                timestamps = item.get("Timestamps", [])
                values = item.get("Values", [])
                if len(timestamps) != len(values):
                    raise TelemetryCollectionError(
                        f"Mismatched Timestamps ({len(timestamps)}) and Values ({len(values)}) "
                        f"for metric '{spec.metric_name}'."
                    )

                for raw_ts, raw_val in zip(timestamps, values):
                    ts = pd.Timestamp(raw_ts)
                    if ts.tzinfo is None:
                        ts = ts.tz_localize("UTC")
                    else:
                        ts = ts.tz_convert("UTC")
                    if ts in series_map[qid]:
                        raise MissingMetricsError(
                            f"Duplicate timestamp {ts.isoformat()} returned for metric '{spec.metric_name}'."
                        )
                    series_map[qid][ts] = normalize_metric_value(
                        spec, raw_val, self.config.period_seconds
                    )

            next_token = response.get("NextToken")
            if not next_token:
                break
            if page == max_pages - 1:
                raise TelemetryCollectionError(
                    f"Exceeded max pagination limit ({max_pages}) while fetching CloudWatch metrics."
                )

        ordered_map = {
            qid: sorted(points.items(), key=lambda pair: pair[0])
            for qid, points in series_map.items()
        }
        return ordered_map, tuple(sorted(partial_queries))

    def collect_instance_telemetry(
        self,
        instance_id: str,
        *,
        end_time: datetime | None = None,
        allow_partial_status: bool = False,
    ) -> TelemetryCollectionResult:
        """Collect, normalize, and strictly validate >=15 consecutive 1-minute observations."""
        if not instance_id or not instance_id.strip():
            raise ValueError("instance_id cannot be empty.")
        clean_id = instance_id.strip()

        start_time, resolved_end = self.compute_query_window(end_time=end_time)
        queries = self.build_get_metric_data_queries(clean_id)
        series_map, partial_queries = self._fetch_paginated_metric_data(
            queries=queries,
            start_time=start_time,
            end_time=resolved_end,
        )

        if partial_queries and not allow_partial_status:
            missing_names = [self._specs_by_id[qid].metric_name for qid in partial_queries]
            raise MissingMetricsError(
                f"CloudWatch returned PartialData for metrics {missing_names} on instance '{clean_id}'."
            )

        # Verify every required metric returned observations and align without fabricating gaps
        missing_entirely = [
            f"{spec.metric_name} ({spec.source_category})"
            for spec in self.specs
            if not series_map[spec.query_id]
        ]
        if missing_entirely:
            raise MissingMetricsError(
                f"Missing required CloudWatch metrics for instance '{clean_id}': {missing_entirely}"
            )

        all_timestamps = sorted(
            {ts for points in series_map.values() for ts, _ in points}
        )
        per_metric_lookup = {
            qid: dict(points) for qid, points in series_map.items()
        }

        complete_rows: list[dict[str, Any]] = []
        incomplete_timestamps: list[str] = []
        for ts in all_timestamps:
            missing_at_ts = [
                spec.metric_name
                for spec in self.specs
                if ts not in per_metric_lookup[spec.query_id]
            ]
            if missing_at_ts:
                incomplete_timestamps.append(f"{ts.isoformat()} (missing: {missing_at_ts})")
                continue

            row: dict[str, Any] = {"timestamp": ts, "instance_id": clean_id}
            for spec in self.specs:
                val = per_metric_lookup[spec.query_id][ts]
                row[spec.feature_name] = int(round(val)) if spec.feature_name == "request_count" else val
            complete_rows.append(row)

        if incomplete_timestamps:
            raise MissingMetricsError(
                f"Incomplete metric periods detected for '{clean_id}' (refusing to fabricate missing values): "
                f"{incomplete_timestamps[:5]}"
            )

        if len(complete_rows) < self.config.min_consecutive_observations:
            raise MissingMetricsError(
                f"Instance '{clean_id}' has {len(complete_rows)} complete observations; "
                f"at least {self.config.min_consecutive_observations} consecutive 1-minute observations are required."
            )

        df = pd.DataFrame(complete_rows)[[*METADATA_COLUMNS, *FEATURE_COLUMNS]]
        df = df.sort_values("timestamp").reset_index(drop=True)

        # Reject duplicate timestamps or irregular intervals (must be consecutive 60s steps)
        if df["timestamp"].duplicated().any():
            raise MissingMetricsError(f"Duplicate timestamps detected for instance '{clean_id}'.")

        diffs = df["timestamp"].diff().dropna()
        expected_step = pd.Timedelta(seconds=self.config.period_seconds)
        irregular = diffs[diffs != expected_step]
        if not irregular.empty:
            raise MissingMetricsError(
                f"Irregular sampling intervals detected for '{clean_id}': "
                f"expected {expected_step}, got {[str(d) for d in irregular.unique()]}. "
                "Verify 1-minute CloudWatch Detailed Monitoring and agent intervals."
            )

        return TelemetryCollectionResult(
            instance_id=clean_id,
            source_mode=self.config.telemetry_mode,
            telemetry_df=df,
            start_time_utc=start_time,
            end_time_utc=resolved_end,
            observation_count=len(df),
            partial_data_queries=partial_queries,
        )

    def collect_fleet_telemetry(
        self,
        instance_ids: Sequence[str],
        *,
        end_time: datetime | None = None,
        allow_partial_status: bool = False,
    ) -> pd.DataFrame:
        """Collect and combine validated telemetry across multiple EC2 instances."""
        if not instance_ids:
            raise ValueError("instance_ids cannot be empty.")

        frames = [
            self.collect_instance_telemetry(
                inst_id,
                end_time=end_time,
                allow_partial_status=allow_partial_status,
            ).telemetry_df
            for inst_id in instance_ids
        ]
        combined = pd.concat(frames, ignore_index=True)
        return combined.sort_values(["timestamp", "instance_id"]).reset_index(drop=True)


def prepare_single_inference_inputs(
    result: TelemetryCollectionResult,
    *,
    required_history_records: int = 15,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Split collected consecutive observations into (latest_record, prior_history_df)."""
    if len(result.telemetry_df) < required_history_records:
        raise MissingMetricsError(
            f"Need at least {required_history_records} observations for single-record inference; "
            f"got {len(result.telemetry_df)}."
        )
    ordered = result.telemetry_df.sort_values("timestamp").reset_index(drop=True)
    history_df = ordered.iloc[-(required_history_records):-1].copy()
    latest_row = ordered.iloc[-1].to_dict()
    latest_row["timestamp"] = pd.Timestamp(latest_row["timestamp"]).isoformat()
    return latest_row, history_df

"""Local zero-cost mock CloudWatch client for Phase 5A telemetry integration."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import numpy as np

MockScenario = Literal["normal", "cpu_saturation"]


class MockCloudWatchClient:
    """Drop-in mock replacement for boto3 CloudWatch client emitting GetMetricData responses."""

    def __init__(
        self,
        *,
        seed: int = 42,
        scenario: MockScenario = "normal",
        period_seconds: int = 60,
    ) -> None:
        self.seed = seed
        self.scenario = scenario
        self.period_seconds = period_seconds

    def get_metric_data(
        self,
        *,
        MetricDataQueries: list[dict[str, Any]],
        StartTime: datetime,
        EndTime: datetime,
        ScanBy: str = "TimestampAscending",
        NextToken: str | None = None,
    ) -> dict[str, Any]:
        """Generate deterministic CloudWatch-formatted metric series with zero AWS API calls."""
        _ = (ScanBy, NextToken)
        start_utc = StartTime.astimezone(timezone.utc).replace(second=0, microsecond=0)
        end_utc = EndTime.astimezone(timezone.utc).replace(second=0, microsecond=0)

        timestamps: list[datetime] = []
        cursor = start_utc
        while cursor < end_utc:
            timestamps.append(cursor)
            cursor += timedelta(seconds=self.period_seconds)

        n = len(timestamps)
        rng = np.random.default_rng(self.seed)
        idx = np.arange(n, dtype=np.float64)

        req_counts = np.round(430.0 + 35.0 * np.sin(idx / 5.0) + rng.normal(0.0, 12.0, size=n))
        req_counts = np.clip(req_counts, 50.0, None)

        cpu = np.clip(32.0 + 0.03 * (req_counts - 400.0) + rng.normal(0.0, 1.5, size=n), 5.0, 80.0)
        mem = np.clip(47.5 + 0.15 * idx + rng.normal(0.0, 0.8, size=n), 20.0, 78.0)
        disk = np.clip(41.5 + 0.02 * idx + rng.normal(0.0, 0.15, size=n), 20.0, 75.0)

        net_in_mbps = np.clip(8.0 + 0.065 * req_counts + rng.normal(0.0, 1.5, size=n), 2.0, None)
        net_out_mbps = np.clip(1.32 * net_in_mbps + rng.normal(0.0, 2.0, size=n), 2.0, None)
        latency_ms = np.clip(26.0 + 0.015 * req_counts + rng.normal(0.0, 2.2, size=n), 10.0, 120.0)
        err_pct = np.clip(0.20 + rng.exponential(0.05, size=n), 0.0, 1.8)

        if self.scenario == "cpu_saturation" and n >= 3:
            # Escalate final 3 observations to simulate an emerging CPU saturation incident
            cpu[-3:] = np.array([88.5, 94.2, 97.6])
            latency_ms[-3:] = np.array([165.0, 240.0, 315.0])
            err_pct[-3:] = np.array([2.4, 4.1, 5.8])

        # Convert Mbps back to raw CloudWatch Bytes summed over period_seconds
        bytes_factor = (float(self.period_seconds) * 1_000_000.0) / 8.0
        raw_series_by_metric: dict[str, list[float]] = {
            "CPUUtilization": [round(float(v), 3) for v in cpu],
            "mem_used_percent": [round(float(v), 3) for v in mem],
            "disk_used_percent": [round(float(v), 3) for v in disk],
            "NetworkIn": [round(float(v * bytes_factor), 2) for v in net_in_mbps],
            "NetworkOut": [round(float(v * bytes_factor), 2) for v in net_out_mbps],
            "ResponseLatencyMs": [round(float(v), 3) for v in latency_ms],
            "ErrorRatePercent": [round(float(v), 3) for v in err_pct],
            "RequestCount": [float(int(v)) for v in req_counts],
        }

        results: list[dict[str, Any]] = []
        for query in MetricDataQueries:
            metric_name = query["MetricStat"]["Metric"]["MetricName"]
            values = raw_series_by_metric.get(metric_name)
            if values is None:
                raise ValueError(f"MockCloudWatchClient does not define metric '{metric_name}'.")
            results.append(
                {
                    "Id": query["Id"],
                    "Label": metric_name,
                    "Timestamps": list(timestamps),
                    "Values": values,
                    "StatusCode": "Complete",
                }
            )

        return {
            "MetricDataResults": results,
            "ResponseMetadata": {"HTTPStatusCode": 200},
        }

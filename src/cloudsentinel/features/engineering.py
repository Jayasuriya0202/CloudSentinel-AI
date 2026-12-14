"""Causal, leakage-free per-instance temporal and cross-metric feature engineering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cloudsentinel.ingestion.schema import (
    EVALUATION_ONLY_COLUMNS,
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
)


def build_engineered_feature_names(
    base_columns: tuple[str, ...] = FEATURE_COLUMNS,
    rolling_windows: tuple[int, ...] = (5, 15),
    diff_lags: tuple[int, ...] = (1, 5),
) -> tuple[str, ...]:
    """Return the deterministic ordered list of engineered model feature names."""
    names: list[str] = list(base_columns)
    for col in base_columns:
        for window in rolling_windows:
            names.append(f"{col}_roll{window}_mean")
        names.append(f"{col}_roll{max(rolling_windows)}_std")
        for lag in diff_lags:
            names.append(f"{col}_diff_{lag}")

    names.extend(
        [
            "latency_per_request",
            "network_total_mbps",
            "network_io_ratio",
            "cpu_memory_product",
            "error_latency_index",
        ]
    )
    return tuple(names)


@dataclass(frozen=True)
class FeatureEngineer:
    """Compute causal per-instance rolling, rate-of-change, and cross-metric features."""

    rolling_windows: tuple[int, ...] = (5, 15)
    diff_lags: tuple[int, ...] = (1, 5)

    @property
    def required_history_records(self) -> int:
        return max(max(self.rolling_windows), max(self.diff_lags) + 1)

    @property
    def feature_columns(self) -> tuple[str, ...]:
        return build_engineered_feature_names(
            FEATURE_COLUMNS, self.rolling_windows, self.diff_lags
        )

    def _compute_instance_features(self, inst_df: pd.DataFrame) -> pd.DataFrame:
        """Compute strictly causal features on a single timestamp-sorted instance frame."""
        out: dict[str, pd.Series | np.ndarray] = {}
        std_window = max(self.rolling_windows)

        for col in FEATURE_COLUMNS:
            series = inst_df[col].astype(np.float64)
            out[col] = series
            for window in self.rolling_windows:
                out[f"{col}_roll{window}_mean"] = series.rolling(
                    window=window, min_periods=1
                ).mean()
            out[f"{col}_roll{std_window}_std"] = (
                series.rolling(window=std_window, min_periods=1).std(ddof=0).fillna(0.0)
            )
            for lag in self.diff_lags:
                out[f"{col}_diff_{lag}"] = series.diff(lag).fillna(0.0)

        req = np.maximum(inst_df["request_count"].to_numpy(dtype=np.float64), 1.0)
        net_in = inst_df["network_in_mbps"].to_numpy(dtype=np.float64)
        net_out = inst_df["network_out_mbps"].to_numpy(dtype=np.float64)
        cpu = inst_df["cpu_utilization_pct"].to_numpy(dtype=np.float64)
        mem = inst_df["memory_utilization_pct"].to_numpy(dtype=np.float64)
        lat = inst_df["response_latency_ms"].to_numpy(dtype=np.float64)
        err = inst_df["error_rate_pct"].to_numpy(dtype=np.float64)

        out["latency_per_request"] = lat / req
        out["network_total_mbps"] = net_in + net_out
        out["network_io_ratio"] = net_out / np.maximum(net_in, 1e-3)
        out["cpu_memory_product"] = (cpu * mem) / 100.0
        out["error_latency_index"] = err * np.log1p(np.maximum(lat, 0.0))

        return pd.DataFrame(out, index=inst_df.index)

    def transform(
        self,
        df: pd.DataFrame,
        *,
        history_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Transform telemetry rows into leakage-free engineered features aligned to df.index."""
        required = set(METADATA_COLUMNS) | set(FEATURE_COLUMNS)
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"Missing required columns for feature engineering: {missing}")

        if df.empty:
            return pd.DataFrame(columns=list(self.feature_columns), dtype=np.float64)

        target_df = df.copy()
        target_df["timestamp"] = pd.to_datetime(target_df["timestamp"], utc=True)
        target_df["_is_target"] = True
        target_df["_orig_pos"] = np.arange(len(target_df), dtype=np.int64)

        if history_df is not None and not history_df.empty:
            hist = history_df.copy()
            hist["timestamp"] = pd.to_datetime(hist["timestamp"], utc=True)
            hist["_is_target"] = False
            hist["_orig_pos"] = -1
            combined = pd.concat([hist, target_df], ignore_index=True)
        else:
            combined = target_df.reset_index(drop=True)

        combined = combined.sort_values(["instance_id", "timestamp", "_is_target"]).reset_index(
            drop=True
        )

        per_instance_frames = [
            self._compute_instance_features(group)
            for _, group in combined.groupby("instance_id", sort=False)
        ]
        engineered_all = pd.concat(per_instance_frames).sort_index()

        target_mask = combined["_is_target"].to_numpy()
        result = engineered_all.loc[target_mask].copy()
        result["_orig_pos"] = combined.loc[target_mask, "_orig_pos"].to_numpy()
        result = result.sort_values("_orig_pos").drop(columns=["_orig_pos"])
        result.index = df.index

        forbidden = set(METADATA_COLUMNS) | set(EVALUATION_ONLY_COLUMNS)
        leaked = forbidden.intersection(result.columns)
        if leaked:
            raise AssertionError(f"Forbidden columns leaked into engineered features: {leaked}")

        return result[list(self.feature_columns)]


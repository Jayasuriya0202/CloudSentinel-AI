"""Reusable batch and single-record anomaly inference with input validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from cloudsentinel.config.model_config import ModelTrainingConfig
from cloudsentinel.features.engineering import FeatureEngineer
from cloudsentinel.ingestion.schema import FEATURE_COLUMNS, METADATA_COLUMNS, METRIC_BOUNDS


class InferenceValidationError(ValueError):
    """Raised when telemetry passed for inference fails schema or boundary checks."""


@dataclass(frozen=True)
class MetricContribution:
    """Contributing metric indicator ranked by standardized deviation from normal."""

    metric: str
    value: float
    z_deviation: float


@dataclass(frozen=True)
class PredictionResult:
    """Structured anomaly inference output for one telemetry observation."""

    timestamp: str
    instance_id: str
    anomaly_score: float
    is_anomaly: bool
    severity: str
    contributing_metrics: tuple[MetricContribution, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["contributing_metrics"] = [asdict(item) for item in self.contributing_metrics]
        return payload


def _validate_telemetry_frame(df: pd.DataFrame, *, context_name: str = "input") -> pd.DataFrame:
    """Validate required columns, UTC timestamps, numeric finiteness, bounds, and duplicates."""
    if df.empty:
        raise InferenceValidationError(f"{context_name} DataFrame cannot be empty.")

    required = [*METADATA_COLUMNS, *FEATURE_COLUMNS]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise InferenceValidationError(f"{context_name} missing required columns: {missing}")

    cleaned = df.copy()
    if cleaned["instance_id"].isna().any() or (cleaned["instance_id"].astype(str).str.strip() == "").any():
        raise InferenceValidationError(f"{context_name} contains empty or null instance_id values.")

    try:
        cleaned["timestamp"] = pd.to_datetime(cleaned["timestamp"], utc=True)
    except Exception as exc:
        raise InferenceValidationError(f"{context_name} has invalid timestamps: {exc}") from exc

    if cleaned["timestamp"].isna().any():
        raise InferenceValidationError(f"{context_name} contains null timestamps.")

    if cleaned.duplicated(subset=["timestamp", "instance_id"]).any():
        raise InferenceValidationError(f"{context_name} contains duplicate (timestamp, instance_id) rows.")

    for col in FEATURE_COLUMNS:
        numeric_series = pd.to_numeric(cleaned[col], errors="coerce")
        if numeric_series.isna().any():
            raise InferenceValidationError(f"{context_name} column '{col}' contains missing or non-numeric values.")
        arr = numeric_series.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise InferenceValidationError(f"{context_name} column '{col}' contains non-finite values.")
        low, high = METRIC_BOUNDS[col]
        if np.any(arr < low):
            raise InferenceValidationError(f"{context_name} column '{col}' has values below {low}.")
        if high is not None and np.any(arr > high):
            raise InferenceValidationError(f"{context_name} column '{col}' has values above {high}.")
        cleaned[col] = arr

    return cleaned


class AnomalyPredictor:
    """Reusable inference wrapper around a fitted Isolation Forest pipeline and metadata."""

    def __init__(self, pipeline: Pipeline, metadata: dict[str, Any]) -> None:
        self.pipeline = pipeline
        self.metadata = metadata
        self.threshold = float(metadata["threshold"])
        self.severity_thresholds = {
            k: float(v) for k, v in metadata["severity_thresholds"].items()
        }
        self.rolling_windows = tuple(int(w) for w in metadata["rolling_windows"])
        self.diff_lags = tuple(int(lag) for lag in metadata["diff_lags"])
        self.required_history_records = int(metadata["required_history_records"])
        self.expected_features = tuple(metadata["engineered_feature_columns"])
        self.feature_engineer = FeatureEngineer(
            rolling_windows=self.rolling_windows,
            diff_lags=self.diff_lags,
        )

        if tuple(self.feature_engineer.feature_columns) != self.expected_features:
            raise ValueError("FeatureEngineer schema does not match model metadata feature schema.")

        self._feature_groups: dict[str, list[int]] = {
            base_col: [
                idx
                for idx, feat_name in enumerate(self.expected_features)
                if feat_name == base_col or feat_name.startswith(f"{base_col}_")
            ]
            for base_col in FEATURE_COLUMNS
        }

    @classmethod
    def from_artifacts(
        cls,
        pipeline_path: Path | None = None,
        metadata_path: Path | None = None,
    ) -> AnomalyPredictor:
        """Load fitted pipeline and metadata JSON from disk."""
        defaults = ModelTrainingConfig()
        p_path = pipeline_path or defaults.pipeline_path
        m_path = metadata_path or defaults.metadata_path
        if not p_path.is_file():
            raise FileNotFoundError(f"Model pipeline artifact not found: {p_path}")
        if not m_path.is_file():
            raise FileNotFoundError(f"Model metadata artifact not found: {m_path}")

        pipeline = joblib.load(p_path)
        metadata = json.loads(m_path.read_text(encoding="utf-8"))
        return cls(pipeline=pipeline, metadata=metadata)

    def _classify_severity(self, score: float, is_anomaly: bool) -> str:
        if not is_anomaly:
            return "normal"
        if score >= self.severity_thresholds["critical"]:
            return "critical"
        if score >= self.severity_thresholds["high"]:
            return "high"
        if score >= self.severity_thresholds["medium"]:
            return "medium"
        return "low"

    def _top_contributing_metrics(
        self,
        engineered_row: np.ndarray,
        raw_row: pd.Series,
        top_k: int,
    ) -> tuple[MetricContribution, ...]:
        """Rank base metrics by max absolute standardized deviation using fitted scaler."""
        scaler = self.pipeline.named_steps["scaler"]
        scales = np.where(scaler.scale_ < 1e-6, 1.0, scaler.scale_)
        z_vec = np.abs((engineered_row - scaler.mean_) / scales)

        contributions: list[MetricContribution] = []
        for base_col, col_indices in self._feature_groups.items():
            max_z = float(np.max(z_vec[col_indices]))
            contributions.append(
                MetricContribution(
                    metric=base_col,
                    value=round(float(raw_row[base_col]), 4),
                    z_deviation=round(max_z, 4),
                )
            )
        contributions.sort(key=lambda item: item.z_deviation, reverse=True)
        return tuple(contributions[:top_k])

    def predict_batch(
        self,
        df: pd.DataFrame,
        *,
        history_df: pd.DataFrame | None = None,
        top_k_contributors: int = 3,
    ) -> list[PredictionResult]:
        """Score a batch of telemetry records, optionally warm-started with prior history."""
        if top_k_contributors < 1 or top_k_contributors > len(FEATURE_COLUMNS):
            raise ValueError(f"top_k_contributors must be between 1 and {len(FEATURE_COLUMNS)}.")

        cleaned_target = _validate_telemetry_frame(df, context_name="batch input")
        cleaned_history: pd.DataFrame | None = None
        if history_df is not None and not history_df.empty:
            cleaned_history = _validate_telemetry_frame(history_df, context_name="history context")
            # Ensure history strictly precedes target records per instance
            target_min = cleaned_target.groupby("instance_id")["timestamp"].min()
            for inst_id, min_ts in target_min.items():
                inst_hist = cleaned_history[cleaned_history["instance_id"] == inst_id]
                if not inst_hist.empty and (inst_hist["timestamp"] >= min_ts).any():
                    raise InferenceValidationError(
                        f"History context for {inst_id} contains timestamps >= target timestamp."
                    )

        X_df = self.feature_engineer.transform(cleaned_target, history_df=cleaned_history)
        X_ordered = X_df[list(self.expected_features)]
        scores = -self.pipeline.decision_function(X_ordered)
        X_arr = X_ordered.to_numpy(dtype=np.float64)

        results: list[PredictionResult] = []
        for idx in range(len(cleaned_target)):
            raw_row = cleaned_target.iloc[idx]
            score = float(scores[idx])
            is_anom = bool(score >= self.threshold)
            severity = self._classify_severity(score, is_anom)
            contributors = self._top_contributing_metrics(X_arr[idx], raw_row, top_k_contributors)
            results.append(
                PredictionResult(
                    timestamp=raw_row["timestamp"].isoformat(),
                    instance_id=str(raw_row["instance_id"]),
                    anomaly_score=round(score, 6),
                    is_anomaly=is_anom,
                    severity=severity,
                    contributing_metrics=contributors,
                )
            )
        return results

    def predict_single(
        self,
        record: dict[str, Any] | pd.Series,
        history: pd.DataFrame | list[dict[str, Any]],
        *,
        top_k_contributors: int = 3,
    ) -> PredictionResult:
        """Score a single telemetry record using required causal historical context."""
        record_dict = record.to_dict() if isinstance(record, pd.Series) else dict(record)
        target_df = _validate_telemetry_frame(pd.DataFrame([record_dict]), context_name="single record")

        history_df = history.copy() if isinstance(history, pd.DataFrame) else pd.DataFrame(history)
        cleaned_history = _validate_telemetry_frame(history_df, context_name="single-record history")

        inst_id = str(target_df.iloc[0]["instance_id"])
        target_ts = target_df.iloc[0]["timestamp"]

        inst_history = cleaned_history[cleaned_history["instance_id"] == inst_id].copy()
        if (inst_history["timestamp"] >= target_ts).any():
            raise InferenceValidationError(
                f"History for single-record scoring must strictly precede target timestamp {target_ts.isoformat()}."
            )

        min_required_past = self.required_history_records - 1
        if len(inst_history) < min_required_past:
            raise InferenceValidationError(
                f"Single-record scoring for {inst_id} requires at least {min_required_past} "
                f"prior observations; received {len(inst_history)}."
            )

        inst_history = inst_history.sort_values("timestamp").tail(min_required_past)
        return self.predict_batch(
            target_df,
            history_df=inst_history,
            top_k_contributors=top_k_contributors,
        )[0]


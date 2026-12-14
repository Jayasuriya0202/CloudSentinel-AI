"""Dual-engine inference service reusing Phase 3 Isolation Forest and Z-Score artifacts."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from api.config import ApiSettings
from api.logging_config import get_logger
from api.schemas import (
    AgreementStatus,
    BatchPredictRequest,
    BatchPredictResponse,
    ContributingMetricOut,
    DualEnginePredictionItem,
    EnginePredictionOut,
    ModelInfoResponse,
    ModelMetricsResponse,
    SinglePredictRequest,
    SinglePredictResponse,
    TelemetryRecord,
)
from cloudsentinel.models.baseline import ZScoreThresholdBaseline
from cloudsentinel.models.predictor import AnomalyPredictor, PredictionResult

logger = get_logger("cloudsentinel.api.inference")

SCORE_DISCLAIMER = (
    "Scores represent unsupervised behavioral deviation relative to synthetic normal "
    "telemetry, not calibrated failure probabilities or validated real-world failure "
    "predictions. Engine agreement is reported for observability only and is not claimed "
    "to improve accuracy without empirical evaluation."
)


class BatchLimitExceededError(ValueError):
    """Raised when a batch request exceeds the configured maximum batch size."""


def _records_to_dataframe(records: list[TelemetryRecord]) -> pd.DataFrame:
    return pd.DataFrame([rec.model_dump() for rec in records])


def _agreement_status(if_anom: bool, z_anom: bool) -> AgreementStatus:
    if if_anom and z_anom:
        return "both_anomalous"
    if not if_anom and not z_anom:
        return "both_normal"
    if if_anom:
        return "isolation_forest_only"
    return "zscore_baseline_only"


def _zscore_severity(score: float, threshold: float, is_anomaly: bool) -> str:
    if not is_anomaly:
        return "normal"
    ratio = score / max(threshold, 1e-6)
    if ratio >= 3.0:
        return "critical"
    if ratio >= 2.0:
        return "high"
    if ratio >= 1.5:
        return "medium"
    return "low"


class DualEngineInferenceService:
    """Coordinates independent Isolation Forest and Z-Score Baseline inference."""

    def __init__(
        self,
        *,
        if_predictor: AnomalyPredictor,
        zscore_baseline: ZScoreThresholdBaseline,
        zscore_threshold: float,
        metadata: dict[str, Any],
        max_batch_size: int,
    ) -> None:
        self.if_predictor = if_predictor
        self.zscore_baseline = zscore_baseline
        self.zscore_threshold = float(zscore_threshold)
        self.metadata = metadata
        self.max_batch_size = max_batch_size
        self.started_at = time.monotonic()

    @classmethod
    def from_settings(cls, settings: ApiSettings) -> DualEngineInferenceService:
        """Load trusted local Joblib and JSON artifacts once at startup."""
        if not settings.baseline_path.is_file():
            raise FileNotFoundError(f"Baseline artifact not found: {settings.baseline_path}")

        if_predictor = AnomalyPredictor.from_artifacts(
            pipeline_path=settings.pipeline_path,
            metadata_path=settings.metadata_path,
        )
        baseline_bundle = joblib.load(settings.baseline_path)
        zscore_baseline: ZScoreThresholdBaseline = baseline_bundle["model"]
        zscore_threshold = float(baseline_bundle["threshold"])
        metadata = json.loads(settings.metadata_path.read_text(encoding="utf-8"))

        logger.info(
            "Loaded model artifacts",
            extra={
                "event": "artifacts_loaded",
            },
        )
        return cls(
            if_predictor=if_predictor,
            zscore_baseline=zscore_baseline,
            zscore_threshold=zscore_threshold,
            metadata=metadata,
            max_batch_size=settings.max_batch_size,
        )

    @property
    def model_name(self) -> str:
        return str(self.metadata["model_name"])

    @property
    def model_version(self) -> str:
        return str(self.metadata["model_version"])

    @property
    def uptime_seconds(self) -> float:
        return round(time.monotonic() - self.started_at, 3)

    def _zscore_contributors(
        self, row: pd.Series, top_k: int
    ) -> list[ContributingMetricOut]:
        assert self.zscore_baseline.means_ is not None and self.zscore_baseline.stds_ is not None
        cols = self.zscore_baseline.feature_columns
        values = np.array([float(row[c]) for c in cols], dtype=np.float64)
        z_devs = np.abs((values - self.zscore_baseline.means_) / self.zscore_baseline.stds_)
        ranked = sorted(
            (
                ContributingMetricOut(
                    metric=col,
                    value=round(float(val), 4),
                    z_deviation=round(float(z_val), 4),
                )
                for col, val, z_val in zip(cols, values, z_devs)
            ),
            key=lambda item: item.z_deviation,
            reverse=True,
        )
        return ranked[:top_k]

    def _combine_prediction(
        self,
        if_res: PredictionResult,
        raw_row: pd.Series,
        z_score: float,
        top_k: int,
    ) -> DualEnginePredictionItem:
        z_anom = bool(z_score >= self.zscore_threshold)
        z_sev = _zscore_severity(z_score, self.zscore_threshold, z_anom)
        z_contrib = self._zscore_contributors(raw_row, top_k)

        if_out = EnginePredictionOut(
            anomaly_score=if_res.anomaly_score,
            threshold=self.if_predictor.threshold,
            is_anomaly=if_res.is_anomaly,
            severity=if_res.severity,  # type: ignore[arg-type]
            contributing_metrics=[
                ContributingMetricOut(
                    metric=c.metric, value=c.value, z_deviation=c.z_deviation
                )
                for c in if_res.contributing_metrics
            ],
        )
        z_out = EnginePredictionOut(
            anomaly_score=round(float(z_score), 6),
            threshold=round(self.zscore_threshold, 6),
            is_anomaly=z_anom,
            severity=z_sev,  # type: ignore[arg-type]
            contributing_metrics=z_contrib,
        )
        return DualEnginePredictionItem(
            timestamp=if_res.timestamp,
            instance_id=if_res.instance_id,
            model_version=self.model_version,
            isolation_forest=if_out,
            zscore_baseline=z_out,
            engines_agree=(if_res.is_anomaly == z_anom),
            agreement_status=_agreement_status(if_res.is_anomaly, z_anom),
        )

    def get_model_info(self) -> ModelInfoResponse:
        return ModelInfoResponse(
            model_name=self.model_name,
            model_version=self.model_version,
            created_at_utc=str(self.metadata["created_at_utc"]),
            random_state=int(self.metadata["random_state"]),
            required_history_records=int(self.metadata["required_history_records"]),
            base_feature_columns=list(self.metadata["base_feature_columns"]),
            engineered_feature_count=int(len(self.metadata["engineered_feature_columns"])),
            engineered_feature_columns=list(self.metadata["engineered_feature_columns"]),
            excluded_columns=list(self.metadata["excluded_columns"]),
            hyperparameters=dict(self.metadata["hyperparameters"]),
            isolation_forest_threshold=float(self.metadata["threshold"]),
            severity_thresholds={
                k: float(v) for k, v in self.metadata["severity_thresholds"].items()
            },
            zscore_baseline_threshold=round(self.zscore_threshold, 6),
            score_convention=str(self.metadata["score_convention"]),
            disclaimer=SCORE_DISCLAIMER,
        )

    def get_model_metrics(self) -> ModelMetricsResponse:
        return ModelMetricsResponse(
            model_name=self.model_name,
            model_version=self.model_version,
            training_summary=dict(self.metadata["training_summary"]),
            isolation_forest={
                "validation": self.metadata["validation_metrics"],
                "test": self.metadata["test_metrics"],
                "test_per_scenario_recall": self.metadata["test_per_scenario_recall"],
            },
            zscore_baseline={
                "validation": self.metadata["baseline_validation_metrics"],
                "test": self.metadata["baseline_test_metrics"],
                "test_per_scenario_recall": self.metadata["baseline_test_per_scenario_recall"],
            },
            disclaimer=SCORE_DISCLAIMER,
        )

    def predict_single(self, request: SinglePredictRequest) -> SinglePredictResponse:
        record_dict = request.record.model_dump()
        history_df = _records_to_dataframe(request.history)
        target_df = pd.DataFrame([record_dict])

        if_res = self.if_predictor.predict_single(
            record_dict,
            history_df,
            top_k_contributors=request.top_k_contributors,
        )
        z_score = float(self.zscore_baseline.score_samples(target_df)[0])
        combined = self._combine_prediction(
            if_res, target_df.iloc[0], z_score, request.top_k_contributors
        )
        return SinglePredictResponse(
            **combined.model_dump(),
            disclaimer=SCORE_DISCLAIMER,
        )

    def predict_batch(self, request: BatchPredictRequest) -> BatchPredictResponse:
        if len(request.records) > self.max_batch_size:
            raise BatchLimitExceededError(
                f"Batch size {len(request.records)} exceeds configured limit of {self.max_batch_size}."
            )

        target_df = _records_to_dataframe(request.records)
        history_df = _records_to_dataframe(request.history) if request.history else None

        if_results = self.if_predictor.predict_batch(
            target_df,
            history_df=history_df,
            top_k_contributors=request.top_k_contributors,
        )
        z_scores = self.zscore_baseline.score_samples(target_df)

        predictions = [
            self._combine_prediction(
                if_res,
                target_df.iloc[idx],
                float(z_scores[idx]),
                request.top_k_contributors,
            )
            for idx, if_res in enumerate(if_results)
        ]

        if_anom_count = sum(1 for p in predictions if p.isolation_forest.is_anomaly)
        z_anom_count = sum(1 for p in predictions if p.zscore_baseline.is_anomaly)
        agree_count = sum(1 for p in predictions if p.engines_agree)

        return BatchPredictResponse(
            model_version=self.model_version,
            total_records=len(predictions),
            isolation_forest_anomaly_count=if_anom_count,
            zscore_baseline_anomaly_count=z_anom_count,
            agreement_count=agree_count,
            predictions=predictions,
            disclaimer=SCORE_DISCLAIMER,
        )


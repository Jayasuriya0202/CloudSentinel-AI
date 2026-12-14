"""Phase 3 pytest suite: feature leakage, reproducibility, serialization, validation, and inference."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cloudsentinel.config.dataset_config import DatasetConfig
from cloudsentinel.config.model_config import ModelTrainingConfig
from cloudsentinel.features.engineering import FeatureEngineer
from cloudsentinel.ingestion.schema import EVALUATION_ONLY_COLUMNS, METADATA_COLUMNS
from cloudsentinel.ingestion.synthetic_generator import generate_synthetic_telemetry
from cloudsentinel.models.predictor import (
    AnomalyPredictor,
    InferenceValidationError,
)


@pytest.fixture(scope="module")
def sample_telemetry() -> pd.DataFrame:
    cfg = DatasetConfig(total_records=1_000, num_instances=5, random_seed=42)
    return generate_synthetic_telemetry(cfg)


def test_feature_engineering_causality_and_instance_isolation(
    sample_telemetry: pd.DataFrame,
) -> None:
    """Features at time t must never depend on future rows or other instances."""
    engineer = FeatureEngineer(rolling_windows=(5, 15), diff_lags=(1, 5))
    baseline_feats = engineer.transform(sample_telemetry)

    for forbidden in (*METADATA_COLUMNS, *EVALUATION_ONLY_COLUMNS):
        assert forbidden not in baseline_feats.columns

    # 1. Perturb future timestamps for instance 0 after step 50
    inst_ids = sorted(sample_telemetry["instance_id"].unique())
    inst0 = inst_ids[0]
    inst1 = inst_ids[1]

    inst0_times = sorted(sample_telemetry.loc[sample_telemetry["instance_id"] == inst0, "timestamp"].unique())
    cutoff_ts = inst0_times[50]

    future_perturbed = sample_telemetry.copy()
    future_mask = (future_perturbed["instance_id"] == inst0) & (
        future_perturbed["timestamp"] > cutoff_ts
    )
    future_perturbed.loc[future_mask, "cpu_utilization_pct"] = 99.9
    future_perturbed.loc[future_mask, "response_latency_ms"] = 2500.0
    future_feats = engineer.transform(future_perturbed)

    early_inst0_mask = (sample_telemetry["instance_id"] == inst0) & (
        sample_telemetry["timestamp"] <= cutoff_ts
    )
    pd.testing.assert_frame_equal(
        baseline_feats.loc[early_inst0_mask],
        future_feats.loc[early_inst0_mask],
    )

    # 2. Perturb another instance (inst1) completely -> inst0 features must not change
    cross_perturbed = sample_telemetry.copy()
    cross_perturbed.loc[cross_perturbed["instance_id"] == inst1, "memory_utilization_pct"] = 99.0
    cross_feats = engineer.transform(cross_perturbed)
    inst0_mask = sample_telemetry["instance_id"] == inst0
    pd.testing.assert_frame_equal(
        baseline_feats.loc[inst0_mask],
        cross_feats.loc[inst0_mask],
    )


def test_isolation_forest_training_reproducibility(sample_telemetry: pd.DataFrame) -> None:
    """Training Isolation Forest twice with random_state=42 must yield identical scores."""
    engineer = FeatureEngineer(rolling_windows=(5, 15), diff_lags=(1, 5))
    normal_df = sample_telemetry[sample_telemetry["anomaly_label"] == 0].copy()
    X = engineer.transform(normal_df)

    def fit_and_score() -> np.ndarray:
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    IsolationForest(
                        n_estimators=50,
                        max_samples=256,
                        random_state=42,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        pipe.fit(X)
        return -pipe.decision_function(X.iloc[:100])

    scores_a = fit_and_score()
    scores_b = fit_and_score()
    assert np.allclose(scores_a, scores_b, atol=1e-12)


def test_artifact_serialization_and_reload(tmp_path: Path) -> None:
    """Saved Phase 3 Joblib and JSON artifacts must load and score identically after round-trip."""
    cfg = ModelTrainingConfig()
    assert cfg.pipeline_path.is_file(), f"Missing {cfg.pipeline_path}"
    assert cfg.metadata_path.is_file(), f"Missing {cfg.metadata_path}"

    predictor = AnomalyPredictor.from_artifacts(cfg.pipeline_path, cfg.metadata_path)
    meta = json.loads(cfg.metadata_path.read_text(encoding="utf-8"))
    assert meta["random_state"] == 42
    assert isinstance(meta["threshold"], float)
    assert len(meta["engineered_feature_columns"]) == len(predictor.expected_features)

    # Round-trip serialization check
    roundtrip_path = tmp_path / "roundtrip_pipeline.joblib"
    joblib.dump(predictor.pipeline, roundtrip_path)
    reloaded_pipe = joblib.load(roundtrip_path)

    test_df = pd.read_csv(cfg.test_path).head(50)
    res_orig = predictor.predict_batch(test_df)
    predictor_reloaded = AnomalyPredictor(pipeline=reloaded_pipe, metadata=meta)
    res_reloaded = predictor_reloaded.predict_batch(test_df)

    assert [r.anomaly_score for r in res_orig] == [r.anomaly_score for r in res_reloaded]
    assert [r.is_anomaly for r in res_orig] == [r.is_anomaly for r in res_reloaded]


def test_predictor_input_validation(sample_telemetry: pd.DataFrame) -> None:
    """Predictor must reject malformed inputs, out-of-range values, and insufficient history."""
    cfg = ModelTrainingConfig()
    predictor = AnomalyPredictor.from_artifacts(cfg.pipeline_path, cfg.metadata_path)

    valid_slice = sample_telemetry.head(30).copy()

    # Missing required column
    with pytest.raises(InferenceValidationError, match="missing required columns"):
        predictor.predict_batch(valid_slice.drop(columns=["cpu_utilization_pct"]))

    # NaN metric
    nan_df = valid_slice.copy()
    nan_df.loc[nan_df.index[0], "memory_utilization_pct"] = float("nan")
    with pytest.raises(InferenceValidationError, match="missing or non-numeric"):
        predictor.predict_batch(nan_df)

    # Out-of-bounds CPU (> 100)
    oob_df = valid_slice.copy()
    oob_df.loc[oob_df.index[0], "cpu_utilization_pct"] = 120.0
    with pytest.raises(InferenceValidationError, match="values above 100.0"):
        predictor.predict_batch(oob_df)

    # Negative latency
    neg_df = valid_slice.copy()
    neg_df.loc[neg_df.index[0], "response_latency_ms"] = -5.0
    with pytest.raises(InferenceValidationError, match="values below 0.0"):
        predictor.predict_batch(neg_df)

    # Duplicate (timestamp, instance_id)
    dup_df = pd.concat([valid_slice, valid_slice.iloc[[0]]], ignore_index=True)
    with pytest.raises(InferenceValidationError, match="duplicate"):
        predictor.predict_batch(dup_df)

    # Insufficient single-record history
    inst0 = sorted(sample_telemetry["instance_id"].unique())[0]
    inst_rows = sample_telemetry[sample_telemetry["instance_id"] == inst0].sort_values("timestamp")
    target_row = inst_rows.iloc[20].to_dict()
    too_short_history = inst_rows.iloc[15:20]  # only 5 rows, needs 14
    with pytest.raises(InferenceValidationError, match="requires at least"):
        predictor.predict_single(target_row, too_short_history)

    # Future timestamp in single-record history
    future_history = inst_rows.iloc[6:22]  # includes target timestamp and future row
    with pytest.raises(InferenceValidationError, match="strictly precede"):
        predictor.predict_single(target_row, future_history)


def test_single_and_batch_inference_consistency() -> None:
    """Single-record scoring with history must match batch scoring and preserve row order."""
    cfg = ModelTrainingConfig()
    predictor = AnomalyPredictor.from_artifacts(cfg.pipeline_path, cfg.metadata_path)

    test_df = pd.read_csv(cfg.test_path)
    inst0 = sorted(test_df["instance_id"].unique())[0]
    inst_df = test_df[test_df["instance_id"] == inst0].sort_values("timestamp").reset_index(drop=True)

    # Pick an anomalous point if present in test for inst0, else index 40
    anom_indices = inst_df.index[inst_df["anomaly_label"] == 1].tolist()
    target_idx = next((i for i in anom_indices if i >= 20), 40)

    window_df = inst_df.iloc[target_idx - 14 : target_idx + 1].copy()
    batch_results = predictor.predict_batch(window_df)
    batch_target = batch_results[-1]

    single_record = inst_df.iloc[target_idx].drop(
        labels=["anomaly_label", "anomaly_type", "incident_id"]
    ).to_dict()
    history_df = inst_df.iloc[target_idx - 14 : target_idx].drop(
        columns=["anomaly_label", "anomaly_type", "incident_id"]
    )
    single_result = predictor.predict_single(single_record, history_df)

    assert single_result.timestamp == batch_target.timestamp
    assert single_result.instance_id == batch_target.instance_id
    assert single_result.anomaly_score == batch_target.anomaly_score
    assert single_result.is_anomaly == batch_target.is_anomaly
    assert single_result.severity == batch_target.severity
    assert single_result.contributing_metrics == batch_target.contributing_metrics
    assert len(single_result.contributing_metrics) == 3

    # Shuffled batch must return predictions aligned to shuffled input order
    shuffled = window_df.sample(frac=1.0, random_state=42)
    shuffled_results = predictor.predict_batch(shuffled)
    for row_idx, (_, raw_row) in enumerate(shuffled.iterrows()):
        assert shuffled_results[row_idx].instance_id == raw_row["instance_id"]
        assert pd.Timestamp(shuffled_results[row_idx].timestamp) == pd.Timestamp(raw_row["timestamp"])


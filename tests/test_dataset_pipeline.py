"""Phase 2 pytest tests for reproducibility, validation, anomaly injection, and splits."""

from __future__ import annotations

import pandas as pd
import pytest

from cloudsentinel.config.dataset_config import DatasetConfig
from cloudsentinel.features.dataset_splitter import (
    extract_model_features,
    split_chronologically,
    verify_split_integrity,
)
from cloudsentinel.ingestion.schema import (
    ANOMALY_SCENARIOS,
    EVALUATION_ONLY_COLUMNS,
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
)
from cloudsentinel.ingestion.synthetic_generator import generate_synthetic_telemetry
from cloudsentinel.ingestion.validator import (
    DatasetValidationError,
    validate_telemetry_dataframe,
)


@pytest.fixture(scope="module")
def full_telemetry_df() -> pd.DataFrame:
    """Generate the full 50,000-record dataset once for module-level checks."""
    return generate_synthetic_telemetry(DatasetConfig())


@pytest.fixture()
def small_telemetry_df() -> pd.DataFrame:
    """Generate a smaller deterministic dataset for mutation-based validation tests."""
    cfg = DatasetConfig(total_records=2_500, num_instances=5)
    return generate_synthetic_telemetry(cfg)


def test_generation_reproducibility() -> None:
    """Identical random seeds must produce bit-for-bit identical telemetry."""
    cfg_a = DatasetConfig(total_records=2_500, num_instances=5, random_seed=42)
    cfg_b = DatasetConfig(total_records=2_500, num_instances=5, random_seed=42)
    cfg_diff = DatasetConfig(total_records=2_500, num_instances=5, random_seed=99)

    df_a = generate_synthetic_telemetry(cfg_a)
    df_b = generate_synthetic_telemetry(cfg_b)
    df_diff = generate_synthetic_telemetry(cfg_diff)

    pd.testing.assert_frame_equal(df_a, df_b)
    assert not df_a["cpu_utilization_pct"].equals(df_diff["cpu_utilization_pct"])


def test_full_dataset_targets_and_validation(full_telemetry_df: pd.DataFrame) -> None:
    """Full dataset must meet 50k records, 5 instances, UTC, 90/10 split, and 5 scenarios."""
    report = validate_telemetry_dataframe(
        full_telemetry_df,
        expected_records=50_000,
        expected_anomaly_ratio=0.10,
        ratio_tolerance=0.001,
        raise_on_error=True,
    )
    assert report.is_valid
    assert report.total_records == 50_000
    assert report.num_instances == 5
    assert report.normal_records == 45_000
    assert report.anomalous_records == 5_000
    assert str(full_telemetry_df["timestamp"].dt.tz) == "UTC"

    present_scenarios = set(
        full_telemetry_df.loc[full_telemetry_df["anomaly_label"] == 1, "anomaly_type"].unique()
    )
    assert present_scenarios == set(ANOMALY_SCENARIOS)


def test_validator_catches_corruption(small_telemetry_df: pd.DataFrame) -> None:
    """Schema validator must fail on missing columns, NaNs, duplicates, bounds, and label mismatches."""
    # Missing column
    with pytest.raises(DatasetValidationError, match="Missing required columns"):
        validate_telemetry_dataframe(small_telemetry_df.drop(columns=["cpu_utilization_pct"]))

    # Missing metric value
    nan_df = small_telemetry_df.copy()
    nan_df.loc[0, "memory_utilization_pct"] = float("nan")
    with pytest.raises(DatasetValidationError, match="missing values"):
        validate_telemetry_dataframe(nan_df)

    # Duplicate (timestamp, instance_id)
    dup_df = pd.concat([small_telemetry_df, small_telemetry_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(DatasetValidationError, match="duplicate"):
        validate_telemetry_dataframe(dup_df)

    # Out-of-range percentage
    oob_df = small_telemetry_df.copy()
    oob_df.loc[0, "cpu_utilization_pct"] = 105.0
    with pytest.raises(DatasetValidationError, match="above maximum"):
        validate_telemetry_dataframe(oob_df)

    # Negative latency
    neg_df = small_telemetry_df.copy()
    neg_df.loc[0, "response_latency_ms"] = -1.0
    with pytest.raises(DatasetValidationError, match="below minimum"):
        validate_telemetry_dataframe(neg_df)

    # Incident ID on normal row
    bad_inc_df = small_telemetry_df.copy()
    normal_idx = bad_inc_df.index[bad_inc_df["anomaly_label"] == 0][0]
    bad_inc_df.loc[normal_idx, "incident_id"] = "INC-FAKE"
    with pytest.raises(DatasetValidationError, match="null incident_id"):
        validate_telemetry_dataframe(bad_inc_df)


def test_anomaly_scenarios_signature(full_telemetry_df: pd.DataFrame) -> None:
    """Each injected scenario must visibly shift its target telemetry signature."""
    normal = full_telemetry_df[full_telemetry_df["anomaly_label"] == 0]
    by_type = full_telemetry_df.groupby("anomaly_type")

    assert by_type["cpu_utilization_pct"].mean()["cpu_saturation"] > normal["cpu_utilization_pct"].mean() + 30.0
    assert by_type["memory_utilization_pct"].mean()["memory_leak"] > normal["memory_utilization_pct"].mean() + 20.0
    assert by_type["disk_utilization_pct"].mean()["disk_exhaustion"] > normal["disk_utilization_pct"].mean() + 25.0
    assert by_type["network_in_mbps"].mean()["network_congestion"] > normal["network_in_mbps"].mean() * 2.5
    assert by_type["response_latency_ms"].mean()["application_degradation"] > normal["response_latency_ms"].mean() + 300.0
    assert by_type["error_rate_pct"].mean()["application_degradation"] > normal["error_rate_pct"].mean() + 10.0

    # Memory leak incidents should exhibit positive memory progression from start to end
    leak_incidents = full_telemetry_df[full_telemetry_df["anomaly_type"] == "memory_leak"]
    for _, inc_df in leak_incidents.groupby("incident_id"):
        ordered_inc = inc_df.sort_values("timestamp")
        assert ordered_inc["memory_utilization_pct"].iloc[-1] > ordered_inc["memory_utilization_pct"].iloc[0]


def test_chronological_splits_and_leakage_prevention(full_telemetry_df: pd.DataFrame) -> None:
    """Splits must preserve time order, keep incidents intact, and exclude labels/IDs from features."""
    splits = split_chronologically(full_telemetry_df)
    verify_split_integrity(splits)

    assert len(splits.train) + len(splits.val) + len(splits.test) == len(full_telemetry_df)
    assert set(splits.train["anomaly_type"].unique()) >= set(ANOMALY_SCENARIOS)
    assert set(splits.val["anomaly_type"].unique()) >= set(ANOMALY_SCENARIOS)
    assert set(splits.test["anomaly_type"].unique()) >= set(ANOMALY_SCENARIOS)

    # Normal-only subset check
    assert (splits.train_normal["anomaly_label"] == 0).all()
    assert (splits.train_normal["anomaly_type"] == "normal").all()
    assert len(splits.train_normal) == int((splits.train["anomaly_label"] == 0).sum())

    # Leakage guard check
    model_features = extract_model_features(splits.train_normal)
    assert tuple(model_features.columns) == FEATURE_COLUMNS
    for forbidden_col in (*METADATA_COLUMNS, *EVALUATION_ONLY_COLUMNS):
        assert forbidden_col not in model_features.columns


def test_splitter_snaps_boundary_to_avoid_bisecting_incident(small_telemetry_df: pd.DataFrame) -> None:
    """If an incident crosses the naive split index, splitter must shift boundary to keep it whole."""
    df = small_telemetry_df.sort_values(["timestamp", "instance_id"]).reset_index(drop=True)
    unique_ts = pd.DatetimeIndex(df["timestamp"].drop_duplicates().sort_values())
    naive_cut_idx = int(round(len(unique_ts) * 0.70))

    # Inject a synthetic incident spanning across naive_cut_idx
    span_ts = unique_ts[naive_cut_idx - 3 : naive_cut_idx + 4]
    target_inst = df["instance_id"].iloc[0]
    mask = (df["instance_id"] == target_inst) & (df["timestamp"].isin(span_ts))
    df.loc[mask, "anomaly_label"] = 1
    df.loc[mask, "anomaly_type"] = "cpu_saturation"
    df.loc[mask, "incident_id"] = "INC-BOUNDARY-TEST"

    splits = split_chronologically(df)
    verify_split_integrity(splits)

    in_train = "INC-BOUNDARY-TEST" in set(splits.train["incident_id"].dropna())
    in_val = "INC-BOUNDARY-TEST" in set(splits.val["incident_id"].dropna())
    assert in_train != in_val  # Strictly in one split, never both


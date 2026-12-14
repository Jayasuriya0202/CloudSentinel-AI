"""Schema, integrity, range, and class-distribution validation for telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from cloudsentinel.ingestion.schema import (
    ALL_COLUMNS,
    ALLOWED_ANOMALY_TYPES,
    METRIC_BOUNDS,
    TELEMETRY_NUMERIC_COLUMNS,
)


class DatasetValidationError(ValueError):
    """Raised when telemetry fails schema, integrity, or distribution checks."""


@dataclass(frozen=True)
class ValidationReport:
    """Structured summary of dataset validation results."""

    total_records: int
    num_instances: int
    normal_records: int
    anomalous_records: int
    anomaly_ratio: float
    duplicate_count: int
    missing_non_incident_values: int
    errors: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0


def validate_telemetry_dataframe(
    df: pd.DataFrame,
    *,
    expected_records: int | None = None,
    expected_anomaly_ratio: float | None = None,
    ratio_tolerance: float = 0.02,
    raise_on_error: bool = True,
) -> ValidationReport:
    """Validate schema, UTC timestamps, missing values, duplicates, bounds, and labels."""
    errors: list[str] = []

    missing_cols = [col for col in ALL_COLUMNS if col not in df.columns]
    extra_cols = [col for col in df.columns if col not in ALL_COLUMNS]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
    if extra_cols:
        errors.append(f"Unexpected extra columns: {extra_cols}")

    if df.empty:
        errors.append("Dataset is empty.")

    if expected_records is not None and len(df) != expected_records:
        errors.append(f"Expected {expected_records} records, found {len(df)}.")

    # Timestamp checks
    if "timestamp" in df.columns:
        if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
            errors.append("'timestamp' column must be datetime64 dtype.")
        elif df["timestamp"].dt.tz is None:
            errors.append("'timestamp' column must be timezone-aware UTC.")
        elif str(df["timestamp"].dt.tz) != "UTC":
            errors.append(f"'timestamp' timezone must be UTC, got {df['timestamp'].dt.tz}.")

    # Missing values check (incident_id may be null only for normal rows)
    non_incident_cols = [c for c in ALL_COLUMNS if c != "incident_id" and c in df.columns]
    missing_non_incident = int(df[non_incident_cols].isna().sum().sum()) if non_incident_cols else 0
    if missing_non_incident > 0:
        errors.append(f"Found {missing_non_incident} missing values in required non-incident columns.")

    # Duplicate check
    duplicate_count = 0
    if "timestamp" in df.columns and "instance_id" in df.columns:
        duplicate_count = int(df.duplicated(subset=["timestamp", "instance_id"]).sum())
        if duplicate_count > 0:
            errors.append(f"Found {duplicate_count} duplicate (timestamp, instance_id) rows.")

    # Numeric metric range checks
    for col in TELEMETRY_NUMERIC_COLUMNS:
        if col not in df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            errors.append(f"Metric '{col}' must be numeric.")
            continue
        low, high = METRIC_BOUNDS[col]
        if (df[col] < low).any():
            errors.append(f"Metric '{col}' contains values below minimum {low}.")
        if high is not None and (df[col] > high).any():
            errors.append(f"Metric '{col}' contains values above maximum {high}.")

    # Label, anomaly_type, and incident_id consistency
    normal_records = 0
    anomalous_records = 0
    if {"anomaly_label", "anomaly_type", "incident_id"}.issubset(df.columns):
        invalid_labels = set(df["anomaly_label"].dropna().unique()) - {0, 1}
        if invalid_labels:
            errors.append(f"Invalid anomaly_label values: {sorted(invalid_labels)}")

        invalid_types = set(df["anomaly_type"].dropna().unique()) - set(ALLOWED_ANOMALY_TYPES)
        if invalid_types:
            errors.append(f"Invalid anomaly_type values: {sorted(invalid_types)}")

        normal_mask = df["anomaly_label"] == 0
        anom_mask = df["anomaly_label"] == 1
        normal_records = int(normal_mask.sum())
        anomalous_records = int(anom_mask.sum())

        if (df.loc[normal_mask, "anomaly_type"] != "normal").any():
            errors.append("Normal rows (anomaly_label == 0) must have anomaly_type == 'normal'.")
        if (df.loc[anom_mask, "anomaly_type"] == "normal").any():
            errors.append("Anomalous rows (anomaly_label == 1) cannot have anomaly_type == 'normal'.")
        if df.loc[normal_mask, "incident_id"].notna().any():
            errors.append("Normal rows must have null incident_id.")
        if df.loc[anom_mask, "incident_id"].isna().any():
            errors.append("Anomalous rows must have a non-null incident_id.")

    anomaly_ratio = (anomalous_records / len(df)) if len(df) > 0 else 0.0
    if expected_anomaly_ratio is not None and len(df) > 0:
        if abs(anomaly_ratio - expected_anomaly_ratio) > ratio_tolerance:
            errors.append(
                f"Anomaly ratio {anomaly_ratio:.4f} outside expected "
                f"{expected_anomaly_ratio:.4f} +/- {ratio_tolerance:.4f}."
            )

    num_instances = int(df["instance_id"].nunique()) if "instance_id" in df.columns else 0
    report = ValidationReport(
        total_records=len(df),
        num_instances=num_instances,
        normal_records=normal_records,
        anomalous_records=anomalous_records,
        anomaly_ratio=anomaly_ratio,
        duplicate_count=duplicate_count,
        missing_non_incident_values=missing_non_incident,
        errors=errors,
    )

    if raise_on_error and not report.is_valid:
        raise DatasetValidationError("; ".join(errors))

    return report


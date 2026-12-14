"""Chronological incident-safe splitting and leakage-free feature extraction."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from cloudsentinel.ingestion.schema import (
    EVALUATION_ONLY_COLUMNS,
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
)


@dataclass(frozen=True)
class DatasetSplits:
    """Container for chronological telemetry splits and normal-only training features."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    train_normal: pd.DataFrame
    train_normal_features: pd.DataFrame


def extract_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return strictly model input features, excluding labels and identifiers."""
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Cannot extract features; missing columns: {missing}")

    features = df[list(FEATURE_COLUMNS)].copy()
    forbidden = set(METADATA_COLUMNS) | set(EVALUATION_ONLY_COLUMNS)
    leaked = sorted(forbidden.intersection(features.columns))
    if leaked:
        raise AssertionError(f"Leakage detected in model features: {leaked}")
    return features


def _incident_spans(df: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Compute (min_timestamp, max_timestamp) spans for all non-null incident_ids."""
    anom = df.loc[df["incident_id"].notna(), ["incident_id", "timestamp"]]
    if anom.empty:
        return []
    grouped = anom.groupby("incident_id")["timestamp"].agg(["min", "max"])
    return list(zip(grouped["min"], grouped["max"]))


def _find_incident_safe_cut(
    unique_ts: pd.DatetimeIndex,
    target_idx: int,
    spans: list[tuple[pd.Timestamp, pd.Timestamp]],
    min_idx: int,
    max_idx: int,
) -> int:
    """Find a timestamp cut index closest to target_idx that does not bisect any incident."""

    def is_safe(idx: int) -> bool:
        boundary_ts = unique_ts[idx]
        return not any(start_ts < boundary_ts <= end_ts for start_ts, end_ts in spans)

    if min_idx <= target_idx <= max_idx and is_safe(target_idx):
        return target_idx

    max_offset = max(target_idx - min_idx, max_idx - target_idx)
    for offset in range(1, max_offset + 1):
        for candidate in (target_idx - offset, target_idx + offset):
            if min_idx <= candidate <= max_idx and is_safe(candidate):
                return candidate

    raise ValueError("Unable to find a chronological split boundary without bisecting an incident.")


def verify_split_integrity(splits: DatasetSplits) -> None:
    """Assert strict chronological ordering, zero incident overlap, and normal-only train subset."""
    if splits.train.empty or splits.val.empty or splits.test.empty:
        raise ValueError("All splits (train, val, test) must be non-empty.")

    if not (
        splits.train["timestamp"].max() < splits.val["timestamp"].min()
        and splits.val["timestamp"].max() < splits.test["timestamp"].min()
    ):
        raise ValueError("Chronological ordering violated across train/val/test splits.")

    train_inc = set(splits.train["incident_id"].dropna().unique())
    val_inc = set(splits.val["incident_id"].dropna().unique())
    test_inc = set(splits.test["incident_id"].dropna().unique())

    if (train_inc & val_inc) or (val_inc & test_inc) or (train_inc & test_inc):
        raise ValueError("An incident_id was split across chronological boundaries.")

    if (splits.train_normal["anomaly_label"] != 0).any():
        raise ValueError("train_normal subset contains anomalous records.")

    forbidden = set(METADATA_COLUMNS) | set(EVALUATION_ONLY_COLUMNS)
    if forbidden.intersection(splits.train_normal_features.columns):
        raise ValueError("train_normal_features contains forbidden label or identifier columns.")


def split_chronologically(
    df: pd.DataFrame,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> DatasetSplits:
    """Split telemetry chronologically without bisecting incidents across boundaries."""
    if round(train_ratio + val_ratio + test_ratio, 8) != 1.0:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    ordered = df.sort_values(["timestamp", "instance_id"]).reset_index(drop=True)
    unique_ts = pd.DatetimeIndex(ordered["timestamp"].drop_duplicates().sort_values())
    n_ts = len(unique_ts)
    if n_ts < 3:
        raise ValueError("Need at least 3 distinct timestamps to create train/val/test splits.")

    spans = _incident_spans(ordered)
    target_train_idx = max(1, min(n_ts - 2, int(round(n_ts * train_ratio))))
    train_cut_idx = _find_incident_safe_cut(unique_ts, target_train_idx, spans, 1, n_ts - 2)

    target_val_idx = max(train_cut_idx + 1, min(n_ts - 1, int(round(n_ts * (train_ratio + val_ratio)))))
    val_cut_idx = _find_incident_safe_cut(
        unique_ts, target_val_idx, spans, train_cut_idx + 1, n_ts - 1
    )

    val_start_ts = unique_ts[train_cut_idx]
    test_start_ts = unique_ts[val_cut_idx]

    train_df = ordered.loc[ordered["timestamp"] < val_start_ts].reset_index(drop=True)
    val_df = ordered.loc[
        (ordered["timestamp"] >= val_start_ts) & (ordered["timestamp"] < test_start_ts)
    ].reset_index(drop=True)
    test_df = ordered.loc[ordered["timestamp"] >= test_start_ts].reset_index(drop=True)

    train_normal_df = train_df.loc[train_df["anomaly_label"] == 0].reset_index(drop=True)
    train_normal_features = extract_model_features(train_normal_df)

    splits = DatasetSplits(
        train=train_df,
        val=val_df,
        test=test_df,
        train_normal=train_normal_df,
        train_normal_features=train_normal_features,
    )
    verify_split_integrity(splits)
    return splits


"""Configuration dataclass for Phase 2 synthetic dataset engineering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for reproducible synthetic telemetry generation and splitting."""

    random_seed: int = 42
    total_records: int = 50_000
    num_instances: int = 5
    freq: str = "1min"
    start_timestamp_utc: str = "2026-01-01T00:00:00Z"
    anomaly_ratio: float = 0.10
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    raw_output_path: Path = Path("data/raw/cloud_telemetry.csv")
    processed_dir: Path = Path("data/processed")
    reports_dir: Path = Path("artifacts/reports")

    def __post_init__(self) -> None:
        if self.total_records <= 0 or self.num_instances <= 0:
            raise ValueError("total_records and num_instances must be positive.")
        if self.total_records % self.num_instances != 0:
            raise ValueError("total_records must be divisible by num_instances.")
        if not 0.0 < self.anomaly_ratio < 1.0:
            raise ValueError("anomaly_ratio must be strictly between 0 and 1.")
        ratio_sum = round(self.train_ratio + self.val_ratio + self.test_ratio, 8)
        if ratio_sum != 1.0:
            raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum}.")

    @property
    def records_per_instance(self) -> int:
        return self.total_records // self.num_instances


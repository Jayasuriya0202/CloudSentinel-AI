"""Configuration for Phase 3 Isolation Forest training, tuning, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelTrainingConfig:
    """Configuration for causal feature engineering, tuning, and artifact export."""

    model_name: str = "CloudSentinel-IsolationForest"
    model_version: str = "1.0.0"
    random_state: int = 42
    rolling_windows: tuple[int, ...] = (5, 15)
    diff_lags: tuple[int, ...] = (1, 5)
    required_history_records: int = 15

    # Input data paths (Phase 2 outputs)
    train_path: Path = Path("data/processed/train.csv")
    train_normal_path: Path = Path("data/processed/train_normal.csv")
    val_path: Path = Path("data/processed/val.csv")
    test_path: Path = Path("data/processed/test.csv")

    # Output artifact paths
    models_dir: Path = Path("artifacts/models")
    reports_dir: Path = Path("artifacts/reports")
    pipeline_filename: str = "isolation_forest_pipeline.joblib"
    baseline_filename: str = "baseline_threshold.joblib"
    metadata_filename: str = "model_metadata.json"

    # Hyperparameter search grid evaluated strictly on validation data
    n_estimators_grid: tuple[int, ...] = (100, 200)
    max_samples_grid: tuple[int, ...] = (256, 512, 1024)
    max_features_grid: tuple[float, ...] = (0.7, 1.0)
    max_val_fpr: float = 0.05

    @property
    def pipeline_path(self) -> Path:
        return self.models_dir / self.pipeline_filename

    @property
    def baseline_path(self) -> Path:
        return self.models_dir / self.baseline_filename

    @property
    def metadata_path(self) -> Path:
        return self.models_dir / self.metadata_filename


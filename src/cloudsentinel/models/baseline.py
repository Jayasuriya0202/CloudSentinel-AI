"""Simple threshold-based z-score baseline detector for comparison."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cloudsentinel.ingestion.schema import FEATURE_COLUMNS


@dataclass
class ZScoreThresholdBaseline:
    """Unsupervised multi-metric max-|z-score| baseline fit on normal telemetry."""

    feature_columns: tuple[str, ...] = FEATURE_COLUMNS
    means_: np.ndarray | None = None
    stds_: np.ndarray | None = None

    def fit(self, df_normal: pd.DataFrame) -> ZScoreThresholdBaseline:
        """Estimate per-metric mean and standard deviation from normal-only data."""
        values = df_normal[list(self.feature_columns)].to_numpy(dtype=np.float64)
        self.means_ = np.mean(values, axis=0)
        stds = np.std(values, axis=0)
        self.stds_ = np.where(stds < 1e-6, 1.0, stds)
        return self

    def score_samples(self, df: pd.DataFrame) -> np.ndarray:
        """Compute max absolute z-score across base telemetry metrics (higher = more anomalous)."""
        if self.means_ is None or self.stds_ is None:
            raise RuntimeError("ZScoreThresholdBaseline must be fit before scoring.")
        values = df[list(self.feature_columns)].to_numpy(dtype=np.float64)
        z_scores = np.abs((values - self.means_) / self.stds_)
        return np.max(z_scores, axis=1)


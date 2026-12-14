"""Phase 3 training, validation-only tuning, held-out test evaluation, and artifact export."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cloudsentinel.config.model_config import ModelTrainingConfig
from cloudsentinel.features.dataset_splitter import DatasetSplits, verify_split_integrity
from cloudsentinel.features.engineering import FeatureEngineer
from cloudsentinel.ingestion.schema import EVALUATION_ONLY_COLUMNS, FEATURE_COLUMNS, METADATA_COLUMNS
from cloudsentinel.models.baseline import ZScoreThresholdBaseline
from cloudsentinel.models.evaluation import (
    compute_classification_metrics,
    compute_per_scenario_recall,
    generate_evaluation_plots,
    select_best_threshold,
    write_evaluation_reports,
)


def _load_utc_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def _tail_history_per_instance(df: pd.DataFrame, n_rows: int) -> pd.DataFrame:
    """Extract the most recent n_rows per instance for causal rolling warm-start."""
    ordered = df.sort_values(["instance_id", "timestamp"])
    return ordered.groupby("instance_id", group_keys=False).tail(n_rows).reset_index(drop=True)


def _derive_severity_thresholds(val_scores: np.ndarray, y_val: np.ndarray, base_threshold: float) -> dict[str, float]:
    """Derive monotonic severity tiers above the anomaly threshold using validation scores."""
    anom_above = val_scores[(y_val == 1) & (val_scores >= base_threshold)]
    if len(anom_above) < 4:
        return {
            "low": round(float(base_threshold), 6),
            "medium": round(float(base_threshold + 0.03), 6),
            "high": round(float(base_threshold + 0.07), 6),
            "critical": round(float(base_threshold + 0.12), 6),
        }

    q40, q70, q90 = np.quantile(anom_above, [0.40, 0.70, 0.90])
    med = max(float(q40), float(base_threshold) + 0.01)
    high = max(float(q70), med + 0.02)
    crit = max(float(q90), high + 0.02)
    return {
        "low": round(float(base_threshold), 6),
        "medium": round(med, 6),
        "high": round(high, 6),
        "critical": round(crit, 6),
    }


def train_and_evaluate(config: ModelTrainingConfig | None = None) -> dict[str, Any]:
    """Run full Phase 3 training, validation tuning, test evaluation, and artifact export."""
    cfg = config or ModelTrainingConfig()

    train_df = _load_utc_csv(cfg.train_path)
    train_normal_df = _load_utc_csv(cfg.train_normal_path)
    val_df = _load_utc_csv(cfg.val_path)
    test_df = _load_utc_csv(cfg.test_path)

    # Verify split integrity before training
    engineer = FeatureEngineer(
        rolling_windows=cfg.rolling_windows,
        diff_lags=cfg.diff_lags,
    )
    verify_split_integrity(
        DatasetSplits(
            train=train_df,
            val=val_df,
            test=test_df,
            train_normal=train_normal_df,
            train_normal_features=train_normal_df[list(FEATURE_COLUMNS)],
        )
    )

    history_len = max(0, engineer.required_history_records - 1)
    train_tail = _tail_history_per_instance(train_df, history_len)
    val_tail = _tail_history_per_instance(val_df, history_len)

    # Causal feature engineering: train_normal uses normal-only observations; val/test warm-start from prior split tail
    X_train_normal = engineer.transform(train_normal_df)
    X_val = engineer.transform(val_df, history_df=train_tail)
    X_test = engineer.transform(test_df, history_df=val_tail)

    y_val = val_df["anomaly_label"].to_numpy(dtype=np.int64)
    y_test = test_df["anomaly_label"].to_numpy(dtype=np.int64)

    # 1. Threshold-based baseline fit on train_normal, threshold tuned on val
    baseline = ZScoreThresholdBaseline().fit(train_normal_df)
    base_val_scores = baseline.score_samples(val_df)
    base_threshold = select_best_threshold(y_val, base_val_scores, max_fpr=cfg.max_val_fpr)
    base_val_metrics = compute_classification_metrics(y_val, base_val_scores, base_threshold)

    # 2. Hyperparameter + threshold tuning of Isolation Forest strictly on val
    best_candidate: dict[str, Any] | None = None
    tuning_history: list[dict[str, Any]] = []

    for n_estimators in cfg.n_estimators_grid:
        for max_samples in cfg.max_samples_grid:
            for max_features in cfg.max_features_grid:
                pipeline = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "model",
                            IsolationForest(
                                n_estimators=n_estimators,
                                max_samples=max_samples,
                                max_features=max_features,
                                contamination="auto",
                                random_state=cfg.random_state,
                                n_jobs=1,
                            ),
                        ),
                    ]
                )
                pipeline.fit(X_train_normal)
                val_scores = -pipeline.decision_function(X_val)
                cand_threshold = select_best_threshold(
                    y_val, val_scores, max_fpr=cfg.max_val_fpr
                )
                val_metrics = compute_classification_metrics(y_val, val_scores, cand_threshold)
                params = {
                    "n_estimators": n_estimators,
                    "max_samples": max_samples,
                    "max_features": max_features,
                    "contamination": "auto",
                    "random_state": cfg.random_state,
                }
                tuning_history.append({"params": params, "val_metrics": val_metrics})

                rank_key = (val_metrics["f1"], val_metrics["pr_auc"], val_metrics["roc_auc"])
                if best_candidate is None or rank_key > best_candidate["rank_key"]:
                    best_candidate = {
                        "rank_key": rank_key,
                        "pipeline": pipeline,
                        "params": params,
                        "threshold": cand_threshold,
                        "val_scores": val_scores,
                        "val_metrics": val_metrics,
                    }

    assert best_candidate is not None
    frozen_pipeline: Pipeline = best_candidate["pipeline"]
    frozen_threshold: float = best_candidate["threshold"]
    severity_thresholds = _derive_severity_thresholds(
        best_candidate["val_scores"], y_val, frozen_threshold
    )

    # 3. Single final evaluation on held-out test set
    if_test_scores = -frozen_pipeline.decision_function(X_test)
    if_test_metrics = compute_classification_metrics(y_test, if_test_scores, frozen_threshold)
    if_test_per_scenario = compute_per_scenario_recall(test_df, if_test_scores, frozen_threshold)

    base_test_scores = baseline.score_samples(test_df)
    base_test_metrics = compute_classification_metrics(y_test, base_test_scores, base_threshold)
    base_test_per_scenario = compute_per_scenario_recall(test_df, base_test_scores, base_threshold)

    # 4. Persist Joblib artifacts and JSON metadata
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(frozen_pipeline, cfg.pipeline_path)
    joblib.dump({"model": baseline, "threshold": base_threshold}, cfg.baseline_path)

    metadata: dict[str, Any] = {
        "model_name": cfg.model_name,
        "model_version": cfg.model_version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": cfg.random_state,
        "rolling_windows": list(cfg.rolling_windows),
        "diff_lags": list(cfg.diff_lags),
        "required_history_records": engineer.required_history_records,
        "base_feature_columns": list(FEATURE_COLUMNS),
        "engineered_feature_columns": list(engineer.feature_columns),
        "excluded_columns": [*METADATA_COLUMNS, *EVALUATION_ONLY_COLUMNS],
        "score_convention": "anomaly_score = -pipeline.decision_function(X); higher indicates more anomalous behavior, NOT failure probability",
        "hyperparameters": best_candidate["params"],
        "threshold": round(float(frozen_threshold), 6),
        "severity_thresholds": severity_thresholds,
        "training_summary": {
            "train_normal_records": int(len(train_normal_df)),
            "val_records": int(len(val_df)),
            "test_records": int(len(test_df)),
            "engineered_feature_count": int(X_train_normal.shape[1]),
        },
        "validation_metrics": best_candidate["val_metrics"],
        "test_metrics": if_test_metrics,
        "test_per_scenario_recall": if_test_per_scenario,
        "baseline_validation_metrics": base_val_metrics,
        "baseline_test_metrics": base_test_metrics,
        "baseline_test_per_scenario_recall": base_test_per_scenario,
    }
    cfg.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 5. Generate evaluation plots and reports
    plot_paths = generate_evaluation_plots(
        y_test=y_test,
        if_scores_test=if_test_scores,
        if_threshold=frozen_threshold,
        base_scores_test=base_test_scores,
        if_per_scenario=if_test_per_scenario,
        base_per_scenario=base_test_per_scenario,
        if_test_metrics=if_test_metrics,
        reports_dir=cfg.reports_dir,
    )

    report_payload = {
        "model_name": cfg.model_name,
        "model_version": cfg.model_version,
        "training_records": int(len(train_normal_df)),
        "feature_count": int(X_train_normal.shape[1]),
        "best_hyperparameters": best_candidate["params"],
        "tuning_trials": len(tuning_history),
        "isolation_forest": {
            "val": best_candidate["val_metrics"],
            "test": if_test_metrics,
            "test_per_scenario": if_test_per_scenario,
        },
        "baseline": {
            "val": base_val_metrics,
            "test": base_test_metrics,
            "test_per_scenario": base_test_per_scenario,
        },
    }
    eval_json_path, eval_md_path = write_evaluation_reports(report_payload, cfg.reports_dir)

    return {
        "metadata": metadata,
        "pipeline_path": cfg.pipeline_path,
        "baseline_path": cfg.baseline_path,
        "metadata_path": cfg.metadata_path,
        "plot_paths": plot_paths,
        "eval_json_path": eval_json_path,
        "eval_md_path": eval_md_path,
    }


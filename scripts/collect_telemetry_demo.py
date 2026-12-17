"""Phase 5A mock telemetry collection and dual-engine inference demonstration."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from cloudsentinel.config.aws_config import AwsTelemetryConfig
from cloudsentinel.config.model_config import ModelTrainingConfig
from cloudsentinel.ingestion.cloudwatch_collector import (
    CloudWatchTelemetryCollector,
    prepare_single_inference_inputs,
)
from cloudsentinel.models.predictor import AnomalyPredictor


def main() -> int:
    aws_cfg = AwsTelemetryConfig(telemetry_mode="mock")
    model_cfg = ModelTrainingConfig()
    predictor = AnomalyPredictor.from_artifacts(
        model_cfg.pipeline_path, model_cfg.metadata_path
    )
    baseline_bundle = joblib.load(model_cfg.baseline_path)
    z_model = baseline_bundle["model"]
    z_threshold = float(baseline_bundle["threshold"])

    print("=== CloudSentinel AI — Phase 5A Mock Telemetry Inference Demo ===")
    for scenario in ("normal", "cpu_saturation"):
        collector = CloudWatchTelemetryCollector(aws_cfg, mock_scenario=scenario)
        result = collector.collect_instance_telemetry("i-0cs00000000000001")
        latest_record, history_df = prepare_single_inference_inputs(
            result, required_history_records=predictor.required_history_records
        )
        if_res = predictor.predict_single(latest_record, history_df)

        latest_df = result.telemetry_df.tail(1)
        z_score = float(z_model.score_samples(latest_df)[0])
        z_anom = bool(z_score >= z_threshold)

        print(f"\nScenario: {scenario} (mode={result.source_mode}, rows={result.observation_count})")
        print(f"  Window UTC        : {result.start_time_utc.isoformat()} -> {result.end_time_utc.isoformat()}")
        print(
            f"  Isolation Forest  : score={if_res.anomaly_score:.6f} "
            f"is_anomaly={if_res.is_anomaly} severity={if_res.severity}"
        )
        print(
            f"  Z-Score Baseline  : score={z_score:.6f} threshold={z_threshold:.6f} "
            f"is_anomaly={z_anom}"
        )
        print(
            "  Top Contributors  : "
            + ", ".join(
                f"{c.metric}={c.value} (z={c.z_deviation})"
                for c in if_res.contributing_metrics
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

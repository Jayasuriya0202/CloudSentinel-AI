"""Phase 2 dataset engineering pipeline runner."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from cloudsentinel.config.dataset_config import DatasetConfig
from cloudsentinel.features.dataset_splitter import split_chronologically
from cloudsentinel.features.eda import generate_eda_artifacts
from cloudsentinel.ingestion.synthetic_generator import generate_synthetic_telemetry
from cloudsentinel.ingestion.validator import validate_telemetry_dataframe


def run_dataset_pipeline(config: DatasetConfig | None = None) -> dict[str, object]:
    """Generate, validate, split, and profile the synthetic telemetry dataset."""
    cfg = config or DatasetConfig()

    raw_df = generate_synthetic_telemetry(cfg)
    validation = validate_telemetry_dataframe(
        raw_df,
        expected_records=cfg.total_records,
        expected_anomaly_ratio=cfg.anomaly_ratio,
        ratio_tolerance=0.005,
        raise_on_error=True,
    )

    cfg.raw_output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(cfg.raw_output_path, index=False)

    splits = split_chronologically(
        raw_df,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
    )

    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    split_paths = {
        "train": cfg.processed_dir / "train.csv",
        "val": cfg.processed_dir / "val.csv",
        "test": cfg.processed_dir / "test.csv",
        "train_normal": cfg.processed_dir / "train_normal.csv",
        "train_normal_features": cfg.processed_dir / "train_normal_features.csv",
    }
    splits.train.to_csv(split_paths["train"], index=False)
    splits.val.to_csv(split_paths["val"], index=False)
    splits.test.to_csv(split_paths["test"], index=False)
    splits.train_normal.to_csv(split_paths["train_normal"], index=False)
    splits.train_normal_features.to_csv(split_paths["train_normal_features"], index=False)

    report_paths = generate_eda_artifacts(raw_df, validation, splits, cfg.reports_dir)

    return {
        "validation": validation,
        "raw_path": cfg.raw_output_path,
        "split_paths": split_paths,
        "report_paths": report_paths,
        "splits": splits,
        "raw_df": raw_df,
    }


def main() -> int:
    result = run_dataset_pipeline()
    validation = result["validation"]
    splits = result["splits"]
    raw_df = result["raw_df"]

    print("=== CloudSentinel AI — Phase 2 Dataset Pipeline ===")
    print(f"Total records        : {validation.total_records:,}")
    print(f"Instances            : {validation.num_instances}")
    print(
        f"Class distribution   : normal={validation.normal_records:,} "
        f"({(1.0 - validation.anomaly_ratio) * 100:.2f}%), "
        f"anomalous={validation.anomalous_records:,} ({validation.anomaly_ratio * 100:.2f}%)"
    )
    print("Scenario counts      :")
    for scen, cnt in raw_df.loc[raw_df["anomaly_label"] == 1, "anomaly_type"].value_counts().sort_index().items():
        print(f"  - {scen}: {cnt:,}")
    print(
        f"Splits               : train={len(splits.train):,}, "
        f"val={len(splits.val):,}, test={len(splits.test):,}, "
        f"train_normal={len(splits.train_normal):,}"
    )
    print(f"Raw dataset          : {result['raw_path']}")
    for name, path in result["split_paths"].items():
        print(f"Processed ({name:<21}): {path}")
    for path in result["report_paths"]:
        print(f"Report/EDA artifact  : {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


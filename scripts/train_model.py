"""Phase 3 model training, tuning, evaluation, and artifact export runner."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from cloudsentinel.models.trainer import train_and_evaluate


def main() -> int:
    result = train_and_evaluate()
    meta = result["metadata"]
    if_test = meta["test_metrics"]
    if_val = meta["validation_metrics"]
    base_test = meta["baseline_test_metrics"]
    cm = if_test["confusion_matrix"]

    print("=== CloudSentinel AI — Phase 3 Model Training & Evaluation ===")
    print(f"Model                : {meta['model_name']} v{meta['model_version']}")
    print(f"Train normal rows    : {meta['training_summary']['train_normal_records']:,}")
    print(f"Engineered features  : {meta['training_summary']['engineered_feature_count']}")
    print(f"Best hyperparameters : {meta['hyperparameters']}")
    print(f"Frozen threshold     : {meta['threshold']:.6f}")
    print(f"Severity thresholds  : {meta['severity_thresholds']}")
    print(
        f"Validation (IF)      : P={if_val['precision']:.4f} R={if_val['recall']:.4f} "
        f"F1={if_val['f1']:.4f} ROC-AUC={if_val['roc_auc']:.4f} PR-AUC={if_val['pr_auc']:.4f} "
        f"FPR={if_val['false_positive_rate']:.4f}"
    )
    print(
        f"Held-out Test (IF)   : P={if_test['precision']:.4f} R={if_test['recall']:.4f} "
        f"F1={if_test['f1']:.4f} ROC-AUC={if_test['roc_auc']:.4f} PR-AUC={if_test['pr_auc']:.4f} "
        f"FPR={if_test['false_positive_rate']:.4f}"
    )
    print(
        f"Held-out Test (Base) : P={base_test['precision']:.4f} R={base_test['recall']:.4f} "
        f"F1={base_test['f1']:.4f} ROC-AUC={base_test['roc_auc']:.4f} PR-AUC={base_test['pr_auc']:.4f} "
        f"FPR={base_test['false_positive_rate']:.4f}"
    )
    print(f"Test Confusion Matrix: TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} TP={cm['tp']}")
    print("Test Per-Scenario Recall (IF):")
    for scen, stats in meta["test_per_scenario_recall"].items():
        print(f"  - {scen}: {stats['detected']}/{stats['total']} (recall={stats['recall']:.4f})")
    print(f"Pipeline artifact    : {result['pipeline_path']}")
    print(f"Baseline artifact    : {result['baseline_path']}")
    print(f"Metadata JSON        : {result['metadata_path']}")
    print(f"Eval JSON report     : {result['eval_json_path']}")
    print(f"Eval MD report       : {result['eval_md_path']}")
    for plot_path in result["plot_paths"]:
        print(f"Evaluation plot      : {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


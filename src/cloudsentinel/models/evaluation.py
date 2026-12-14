"""Threshold calibration, classification metrics, per-scenario recall, and evaluation plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from cloudsentinel.ingestion.schema import ANOMALY_SCENARIOS


def select_best_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    max_fpr: float = 0.05,
) -> float:
    """Select an anomaly score threshold on validation data maximizing F1 under an FPR cap."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return float(np.median(scores))

    # precision_recall_curve returns len(thresholds) == len(precisions) - 1
    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1_values = np.where(denom > 0, 2.0 * p * r / denom, 0.0)

    n_neg = int(np.sum(y_true == 0))
    best_threshold: float | None = None
    best_f1 = -1.0

    # Evaluate candidate thresholds sorted by descending F1 for efficiency
    order = np.argsort(-f1_values)
    for idx in order:
        cand_f1 = float(f1_values[idx])
        if cand_f1 <= best_f1:
            break
        thresh = float(thresholds[idx])
        if n_neg > 0:
            fp = int(np.sum((scores >= thresh) & (y_true == 0)))
            fpr = fp / n_neg
            if fpr > max_fpr:
                continue
        best_f1 = cand_f1
        best_threshold = thresh

    if best_threshold is None:
        best_idx = int(np.argmax(f1_values))
        best_threshold = float(thresholds[best_idx])

    return best_threshold


def compute_classification_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute binary anomaly detection metrics at a frozen score threshold."""
    y_pred = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "threshold": round(float(threshold), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 6),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 6),
        "false_positive_rate": round(fpr, 6),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "support_positive": int(np.sum(y_true == 1)),
        "support_negative": int(np.sum(y_true == 0)),
    }


def compute_per_scenario_recall(
    df_eval: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, dict[str, Any]]:
    """Compute recall broken down by each injected anomaly scenario."""
    y_pred = (scores >= threshold).astype(np.int64)
    results: dict[str, dict[str, Any]] = {}
    for scenario in ANOMALY_SCENARIOS:
        mask = (df_eval["anomaly_type"] == scenario).to_numpy()
        total = int(np.sum(mask))
        detected = int(np.sum(y_pred[mask] == 1)) if total > 0 else 0
        results[scenario] = {
            "total": total,
            "detected": detected,
            "recall": round(float(detected / total), 6) if total > 0 else 0.0,
        }
    return results


def generate_evaluation_plots(
    *,
    y_test: np.ndarray,
    if_scores_test: np.ndarray,
    if_threshold: float,
    base_scores_test: np.ndarray,
    if_per_scenario: dict[str, dict[str, Any]],
    base_per_scenario: dict[str, dict[str, Any]],
    if_test_metrics: dict[str, Any],
    reports_dir: Path,
) -> list[Path]:
    """Generate ROC/PR curves, confusion matrix, per-scenario recall, and score plots."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    # 1. ROC & PR Curves (Isolation Forest vs. Threshold Baseline)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    fpr_if, tpr_if, _ = roc_curve(y_test, if_scores_test)
    fpr_base, tpr_base, _ = roc_curve(y_test, base_scores_test)
    axes[0].plot(
        fpr_if,
        tpr_if,
        label=f"Isolation Forest (ROC-AUC={if_test_metrics['roc_auc']:.4f})",
        linewidth=2,
        color="#1D3557",
    )
    axes[0].plot(
        fpr_base,
        tpr_base,
        label=f"Z-Score Baseline (ROC-AUC={roc_auc_score(y_test, base_scores_test):.4f})",
        linewidth=1.8,
        linestyle="--",
        color="#E07A5F",
    )
    axes[0].plot([0, 1], [0, 1], linestyle=":", color="gray")
    axes[0].set_title("Test ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(alpha=0.25)

    p_if, r_if, _ = precision_recall_curve(y_test, if_scores_test)
    p_base, r_base, _ = precision_recall_curve(y_test, base_scores_test)
    axes[1].plot(
        r_if,
        p_if,
        label=f"Isolation Forest (PR-AUC={if_test_metrics['pr_auc']:.4f})",
        linewidth=2,
        color="#1D3557",
    )
    axes[1].plot(
        r_base,
        p_base,
        label=f"Z-Score Baseline (PR-AUC={average_precision_score(y_test, base_scores_test):.4f})",
        linewidth=1.8,
        linestyle="--",
        color="#E07A5F",
    )
    axes[1].set_title("Test Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    roc_pr_path = reports_dir / "eval_roc_pr_curves.png"
    fig.savefig(roc_pr_path, dpi=140)
    plt.close(fig)
    generated.append(roc_pr_path)

    # 2. Confusion Matrix & Per-Scenario Recall
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cm = if_test_metrics["confusion_matrix"]
    cm_arr = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    im = axes[0].imshow(cm_arr, cmap="Blues")
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(["Pred Normal", "Pred Anomaly"])
    axes[0].set_yticklabels(["True Normal", "True Anomaly"])
    axes[0].set_title("Isolation Forest Test Confusion Matrix")
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, f"{cm_arr[i, j]:,}", ha="center", va="center", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    scenarios = list(ANOMALY_SCENARIOS)
    y_pos = np.arange(len(scenarios))
    if_recalls = [if_per_scenario[s]["recall"] for s in scenarios]
    base_recalls = [base_per_scenario[s]["recall"] for s in scenarios]
    bar_h = 0.36
    axes[1].barh(y_pos - bar_h / 2, if_recalls, height=bar_h, label="Isolation Forest", color="#2E86AB")
    axes[1].barh(y_pos + bar_h / 2, base_recalls, height=bar_h, label="Z-Score Baseline", color="#E07A5F")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(scenarios, fontsize=9)
    axes[1].set_xlim(0.0, 1.12)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Recall")
    axes[1].set_title("Test Recall by Anomaly Scenario")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    cm_path = reports_dir / "eval_confusion_matrix_and_recall.png"
    fig.savefig(cm_path, dpi=140)
    plt.close(fig)
    generated.append(cm_path)

    # 3. Anomaly Score Distribution
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.hist(
        if_scores_test[y_test == 0],
        bins=50,
        alpha=0.65,
        density=True,
        label="Normal (test)",
        color="#2E86AB",
    )
    ax.hist(
        if_scores_test[y_test == 1],
        bins=50,
        alpha=0.65,
        density=True,
        label="Anomalous (test)",
        color="#D64550",
    )
    ax.axvline(
        if_threshold,
        color="#111111",
        linestyle="--",
        linewidth=1.8,
        label=f"Frozen Threshold ({if_threshold:.4f})",
    )
    ax.set_title("Isolation Forest Test Anomaly Score Distribution (-decision_function)")
    ax.set_xlabel("Anomaly Score (higher = more anomalous)")
    ax.set_ylabel("Density")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    score_dist_path = reports_dir / "eval_score_distribution.png"
    fig.savefig(score_dist_path, dpi=140)
    plt.close(fig)
    generated.append(score_dist_path)

    return generated


def write_evaluation_reports(
    report_data: dict[str, Any],
    reports_dir: Path,
) -> tuple[Path, Path]:
    """Write model evaluation results to JSON and Markdown files."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "model_evaluation_report.json"
    md_path = reports_dir / "model_evaluation_report.md"

    json_path.write_text(json.dumps(report_data, indent=2), encoding="utf-8")

    if_test = report_data["isolation_forest"]["test"]
    if_val = report_data["isolation_forest"]["val"]
    base_test = report_data["baseline"]["test"]
    cm = if_test["confusion_matrix"]

    lines = [
        "# CloudSentinel AI — Phase 3 Model Evaluation Report",
        "",
        "> **Scope Note:** Anomaly scores measure unsupervised behavioral deviation relative to "
        "normal synthetic training telemetry (`-decision_function`). They are **not** failure "
        "probabilities and do **not** represent validated real-world failure prediction.",
        "",
        "## 1. Frozen Model Configuration",
        f"- **Model:** `{report_data['model_name']}` v`{report_data['model_version']}`",
        f"- **Training Subset:** `train_normal` (`{report_data['training_records']:,}` normal-only rows, `{report_data['feature_count']}` engineered features)",
        f"- **Best Hyperparameters (tuned on `val` only):** `{json.dumps(report_data['best_hyperparameters'])}`",
        f"- **Frozen Threshold (tuned on `val` only):** `{if_test['threshold']:.6f}`",
        "",
        "## 2. Held-Out Test Performance Comparison",
        "| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Isolation Forest (Test)** | {if_test['precision']:.4f} | {if_test['recall']:.4f} | {if_test['f1']:.4f} | {if_test['roc_auc']:.4f} | {if_test['pr_auc']:.4f} | {if_test['false_positive_rate']:.4f} |",
        f"| **Z-Score Baseline (Test)** | {base_test['precision']:.4f} | {base_test['recall']:.4f} | {base_test['f1']:.4f} | {base_test['roc_auc']:.4f} | {base_test['pr_auc']:.4f} | {base_test['false_positive_rate']:.4f} |",
        f"| *Isolation Forest (Val)* | *{if_val['precision']:.4f}* | *{if_val['recall']:.4f}* | *{if_val['f1']:.4f}* | *{if_val['roc_auc']:.4f}* | *{if_val['pr_auc']:.4f}* | *{if_val['false_positive_rate']:.4f}* |",
        "",
        "## 3. Isolation Forest Test Confusion Matrix",
        "| | Predicted Normal | Predicted Anomalous |",
        "| :--- | ---: | ---: |",
        f"| **True Normal** | {cm['tn']:,} | {cm['fp']:,} |",
        f"| **True Anomalous** | {cm['fn']:,} | {cm['tp']:,} |",
        "",
        "## 4. Per-Anomaly-Type Test Recall",
        "| Scenario | Support | IF Detected | IF Recall | Baseline Recall |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for scen in ANOMALY_SCENARIOS:
        if_s = report_data["isolation_forest"]["test_per_scenario"][scen]
        b_s = report_data["baseline"]["test_per_scenario"][scen]
        lines.append(
            f"| `{scen}` | {if_s['total']:,} | {if_s['detected']:,} | "
            f"{if_s['recall']:.4f} | {b_s['recall']:.4f} |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


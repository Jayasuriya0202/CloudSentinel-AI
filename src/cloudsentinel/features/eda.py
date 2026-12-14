"""Exploratory data analysis plots and dataset quality reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cloudsentinel.features.dataset_splitter import DatasetSplits
from cloudsentinel.ingestion.schema import (
    ANOMALY_SCENARIOS,
    EVALUATION_ONLY_COLUMNS,
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
)
from cloudsentinel.ingestion.validator import ValidationReport


def _split_summary(name: str, df: pd.DataFrame) -> dict[str, Any]:
    anom_count = int((df["anomaly_label"] == 1).sum())
    normal_count = int((df["anomaly_label"] == 0).sum())
    scenario_counts = {
        scen: int((df["anomaly_type"] == scen).sum()) for scen in ANOMALY_SCENARIOS
    }
    return {
        "split": name,
        "records": int(len(df)),
        "normal_records": normal_count,
        "anomalous_records": anom_count,
        "anomaly_pct": round((anom_count / len(df)) * 100.0, 4) if len(df) else 0.0,
        "unique_incidents": int(df["incident_id"].dropna().nunique()),
        "start_utc": df["timestamp"].min().isoformat(),
        "end_utc": df["timestamp"].max().isoformat(),
        "scenario_counts": scenario_counts,
    }


def build_quality_report(
    full_df: pd.DataFrame,
    validation: ValidationReport,
    splits: DatasetSplits,
) -> dict[str, Any]:
    """Build a structured quality and split-integrity summary dictionary."""
    metric_stats: dict[str, dict[str, float]] = {}
    for col in FEATURE_COLUMNS:
        series = full_df[col].astype(float)
        metric_stats[col] = {
            "min": round(float(series.min()), 4),
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std()), 4),
            "p50": round(float(series.median()), 4),
            "p95": round(float(series.quantile(0.95)), 4),
            "max": round(float(series.max()), 4),
        }

    scenario_counts = {
        scen: int((full_df["anomaly_type"] == scen).sum()) for scen in ANOMALY_SCENARIOS
    }

    train_inc = set(splits.train["incident_id"].dropna().unique())
    val_inc = set(splits.val["incident_id"].dropna().unique())
    test_inc = set(splits.test["incident_id"].dropna().unique())

    return {
        "dataset_summary": {
            "total_records": validation.total_records,
            "num_instances": validation.num_instances,
            "normal_records": validation.normal_records,
            "anomalous_records": validation.anomalous_records,
            "anomaly_pct": round(validation.anomaly_ratio * 100.0, 4),
            "unique_incidents": int(full_df["incident_id"].dropna().nunique()),
            "start_utc": full_df["timestamp"].min().isoformat(),
            "end_utc": full_df["timestamp"].max().isoformat(),
        },
        "validation": {
            "is_valid": validation.is_valid,
            "duplicate_count": validation.duplicate_count,
            "missing_non_incident_values": validation.missing_non_incident_values,
            "errors": validation.errors,
        },
        "scenario_distribution": scenario_counts,
        "splits": [
            _split_summary("train", splits.train),
            _split_summary("val", splits.val),
            _split_summary("test", splits.test),
        ],
        "leakage_and_integrity": {
            "cross_boundary_incidents": len((train_inc & val_inc) | (val_inc & test_inc) | (train_inc & test_inc)),
            "train_normal_records": int(len(splits.train_normal)),
            "model_feature_columns": list(splits.train_normal_features.columns),
            "excluded_metadata_columns": list(METADATA_COLUMNS),
            "excluded_evaluation_columns": list(EVALUATION_ONLY_COLUMNS),
        },
        "metric_statistics": metric_stats,
    }


def _write_markdown_report(report: dict[str, Any], output_path: Path) -> None:
    ds = report["dataset_summary"]
    val = report["validation"]
    leak = report["leakage_and_integrity"]

    lines = [
        "# CloudSentinel AI — Phase 2 Dataset Quality Report",
        "",
        "## 1. Dataset Overview",
        f"- **Total Records:** {ds['total_records']:,}",
        f"- **Simulated EC2 Instances:** {ds['num_instances']}",
        f"- **UTC Time Range:** `{ds['start_utc']}` to `{ds['end_utc']}`",
        f"- **Normal Records:** {ds['normal_records']:,} ({100.0 - ds['anomaly_pct']:.2f}%)",
        f"- **Anomalous Records:** {ds['anomalous_records']:,} ({ds['anomaly_pct']:.2f}%)",
        f"- **Total Incidents:** {ds['unique_incidents']}",
        "",
        "## 2. Schema & Integrity Validation",
        f"- **Validation Passed:** `{val['is_valid']}`",
        f"- **Duplicates (`timestamp`, `instance_id`):** {val['duplicate_count']}",
        f"- **Missing Non-Incident Values:** {val['missing_non_incident_values']}",
        f"- **Cross-Boundary Incidents:** {leak['cross_boundary_incidents']}",
        f"- **Normal-Only Train Subset Rows:** {leak['train_normal_records']:,}",
        f"- **Model Input Features ({len(leak['model_feature_columns'])}):** `{', '.join(leak['model_feature_columns'])}`",
        f"- **Excluded from Features:** `{', '.join(leak['excluded_metadata_columns'] + leak['excluded_evaluation_columns'])}`",
        "",
        "## 3. Anomaly Scenario Distribution",
        "| Scenario | Records | Share of Anomalies |",
        "| :--- | ---: | ---: |",
    ]

    total_anom = max(1, ds["anomalous_records"])
    for scen, count in report["scenario_distribution"].items():
        lines.append(f"| `{scen}` | {count:,} | {(count / total_anom) * 100:.2f}% |")

    lines.extend(
        [
            "",
            "## 4. Chronological Splits",
            "| Split | Records | Normal | Anomalous | Anomaly % | Incidents | Start (UTC) | End (UTC) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]
    )
    for sp in report["splits"]:
        lines.append(
            f"| `{sp['split']}` | {sp['records']:,} | {sp['normal_records']:,} | "
            f"{sp['anomalous_records']:,} | {sp['anomaly_pct']:.2f}% | {sp['unique_incidents']} | "
            f"`{sp['start_utc']}` | `{sp['end_utc']}` |"
        )

    lines.extend(
        [
            "",
            "## 5. Telemetry Metric Summary",
            "| Metric | Min | Mean | Std | Median (p50) | p95 | Max |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for metric, stats in report["metric_statistics"].items():
        lines.append(
            f"| `{metric}` | {stats['min']:.3f} | {stats['mean']:.3f} | {stats['std']:.3f} | "
            f"{stats['p50']:.3f} | {stats['p95']:.3f} | {stats['max']:.3f} |"
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_eda_artifacts(
    full_df: pd.DataFrame,
    validation: ValidationReport,
    splits: DatasetSplits,
    reports_dir: Path,
) -> list[Path]:
    """Generate EDA plots and JSON/Markdown dataset quality reports."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    generated_paths: list[Path] = []

    # 1. Class & anomaly scenario distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    class_counts = [validation.normal_records, validation.anomalous_records]
    axes[0].bar(["Normal (0)", "Anomalous (1)"], class_counts, color=["#2E86AB", "#D64550"])
    axes[0].set_title("Class Balance (50,000 Records)")
    axes[0].set_ylabel("Record Count")
    for idx, val in enumerate(class_counts):
        axes[0].text(idx, val + 400, f"{val:,}", ha="center", va="bottom", fontsize=9)

    scen_counts = [int((full_df["anomaly_type"] == s).sum()) for s in ANOMALY_SCENARIOS]
    axes[1].barh(list(ANOMALY_SCENARIOS), scen_counts, color="#E07A5F")
    axes[1].set_title("Injected Anomaly Scenarios")
    axes[1].set_xlabel("Record Count")
    axes[1].invert_yaxis()
    for idx, val in enumerate(scen_counts):
        axes[1].text(val + 15, idx, f"{val:,}", va="center", fontsize=9)

    fig.tight_layout()
    dist_plot = reports_dir / "eda_class_and_scenario_distribution.png"
    fig.savefig(dist_plot, dpi=140)
    plt.close(fig)
    generated_paths.append(dist_plot)

    # 2. Normal vs Anomalous metric distributions
    key_metrics = [
        "cpu_utilization_pct",
        "memory_utilization_pct",
        "disk_utilization_pct",
        "response_latency_ms",
        "error_rate_pct",
        "network_out_mbps",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    normal_df = full_df[full_df["anomaly_label"] == 0]
    anom_df = full_df[full_df["anomaly_label"] == 1]
    for ax, col in zip(axes.flat, key_metrics):
        ax.boxplot(
            [normal_df[col].to_numpy(), anom_df[col].to_numpy()],
            tick_labels=["Normal", "Anomalous"],
            showfliers=False,
        )
        ax.set_title(col, fontsize=10)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Telemetry Metric Distributions: Normal vs. Anomalous", fontsize=12)
    fig.tight_layout()
    box_plot = reports_dir / "eda_metric_distributions.png"
    fig.savefig(box_plot, dpi=140)
    plt.close(fig)
    generated_paths.append(box_plot)

    # 3. Time-series excerpt with highlighted incidents for first EC2 instance
    first_inst = sorted(full_df["instance_id"].unique())[0]
    inst_df = full_df[full_df["instance_id"] == first_inst].sort_values("timestamp")
    excerpt = inst_df.iloc[:2880]  # First 48 hours

    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    plot_specs = [
        ("cpu_utilization_pct", "CPU (%)"),
        ("memory_utilization_pct", "Memory (%)"),
        ("response_latency_ms", "Latency (ms)"),
    ]
    anom_points = excerpt[excerpt["anomaly_label"] == 1]
    for ax, (col, ylabel) in zip(axes, plot_specs):
        ax.plot(excerpt["timestamp"], excerpt[col], linewidth=0.9, color="#1D3557", label=col)
        if not anom_points.empty:
            ax.scatter(
                anom_points["timestamp"],
                anom_points[col],
                color="#D64550",
                s=10,
                zorder=3,
                label="Anomalous window",
            )
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)

    axes[0].set_title(f"48-Hour Telemetry Excerpt — {first_inst}")
    axes[-1].set_xlabel("UTC Timestamp")
    fig.tight_layout()
    ts_plot = reports_dir / "eda_timeseries_incidents.png"
    fig.savefig(ts_plot, dpi=140)
    plt.close(fig)
    generated_paths.append(ts_plot)

    # 4. Feature correlation heatmap (full dataset)
    corr = full_df[list(FEATURE_COLUMNS)].corr()
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(np.arange(len(FEATURE_COLUMNS)))
    ax.set_yticks(np.arange(len(FEATURE_COLUMNS)))
    ax.set_xticklabels(FEATURE_COLUMNS, rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(FEATURE_COLUMNS, fontsize=8)
    for i in range(len(FEATURE_COLUMNS)):
        for j in range(len(FEATURE_COLUMNS)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Telemetry Feature Correlation Matrix")
    fig.tight_layout()
    corr_plot = reports_dir / "eda_correlation_heatmap.png"
    fig.savefig(corr_plot, dpi=140)
    plt.close(fig)
    generated_paths.append(corr_plot)

    # 5. Quality report JSON + Markdown
    report_dict = build_quality_report(full_df, validation, splits)
    json_path = reports_dir / "dataset_quality_report.json"
    md_path = reports_dir / "dataset_quality_report.md"
    json_path.write_text(json.dumps(report_dict, indent=2), encoding="utf-8")
    _write_markdown_report(report_dict, md_path)
    generated_paths.extend([json_path, md_path])

    return generated_paths


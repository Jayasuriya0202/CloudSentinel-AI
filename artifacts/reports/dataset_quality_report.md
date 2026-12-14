# CloudSentinel AI — Phase 2 Dataset Quality Report

## 1. Dataset Overview
- **Total Records:** 50,000
- **Simulated EC2 Instances:** 5
- **UTC Time Range:** `2026-01-01T00:00:00+00:00` to `2026-01-07T22:39:00+00:00`
- **Normal Records:** 45,000 (90.00%)
- **Anomalous Records:** 5,000 (10.00%)
- **Total Incidents:** 79

## 2. Schema & Integrity Validation
- **Validation Passed:** `True`
- **Duplicates (`timestamp`, `instance_id`):** 0
- **Missing Non-Incident Values:** 0
- **Cross-Boundary Incidents:** 0
- **Normal-Only Train Subset Rows:** 31,500
- **Model Input Features (8):** `cpu_utilization_pct, memory_utilization_pct, disk_utilization_pct, network_in_mbps, network_out_mbps, response_latency_ms, error_rate_pct, request_count`
- **Excluded from Features:** `timestamp, instance_id, anomaly_label, anomaly_type, incident_id`

## 3. Anomaly Scenario Distribution
| Scenario | Records | Share of Anomalies |
| :--- | ---: | ---: |
| `cpu_saturation` | 1,000 | 20.00% |
| `memory_leak` | 1,000 | 20.00% |
| `disk_exhaustion` | 1,000 | 20.00% |
| `network_congestion` | 1,000 | 20.00% |
| `application_degradation` | 1,000 | 20.00% |

## 4. Chronological Splits
| Split | Records | Normal | Anomalous | Anomaly % | Incidents | Start (UTC) | End (UTC) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `train` | 35,000 | 31,500 | 3,500 | 10.00% | 54 | `2026-01-01T00:00:00+00:00` | `2026-01-05T20:39:00+00:00` |
| `val` | 7,500 | 6,750 | 750 | 10.00% | 12 | `2026-01-05T20:40:00+00:00` | `2026-01-06T21:39:00+00:00` |
| `test` | 7,500 | 6,750 | 750 | 10.00% | 13 | `2026-01-06T21:40:00+00:00` | `2026-01-07T22:39:00+00:00` |

## 5. Telemetry Metric Summary
| Metric | Min | Mean | Std | Median (p50) | p95 | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu_utilization_pct` | 7.660 | 42.632 | 14.705 | 41.022 | 67.259 | 98.989 |
| `memory_utilization_pct` | 33.847 | 52.276 | 6.949 | 51.647 | 62.561 | 98.995 |
| `disk_utilization_pct` | 33.064 | 47.678 | 7.668 | 47.181 | 58.089 | 98.971 |
| `network_in_mbps` | 11.665 | 42.395 | 27.320 | 37.919 | 63.718 | 351.109 |
| `network_out_mbps` | 12.439 | 56.054 | 36.694 | 50.104 | 84.536 | 465.213 |
| `response_latency_ms` | 0.000 | 71.161 | 138.517 | 33.177 | 338.880 | 1050.085 |
| `error_rate_pct` | 0.000 | 1.180 | 3.781 | 0.253 | 6.422 | 31.621 |
| `request_count` | 101.000 | 474.155 | 177.813 | 451.000 | 803.000 | 1208.000 |

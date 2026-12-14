# CloudSentinel AI — Phase 3 Model Evaluation Report

> **Scope Note:** Anomaly scores measure unsupervised behavioral deviation relative to normal synthetic training telemetry (`-decision_function`). They are **not** failure probabilities and do **not** represent validated real-world failure prediction.

## 1. Frozen Model Configuration
- **Model:** `CloudSentinel-IsolationForest` v`1.0.0`
- **Training Subset:** `train_normal` (`31,500` normal-only rows, `53` engineered features)
- **Best Hyperparameters (tuned on `val` only):** `{"n_estimators": 100, "max_samples": 1024, "max_features": 0.7, "contamination": "auto", "random_state": 42}`
- **Frozen Threshold (tuned on `val` only):** `0.094476`

## 2. Held-Out Test Performance Comparison
| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Isolation Forest (Test)** | 0.9528 | 0.8613 | 0.9048 | 0.9916 | 0.9485 | 0.0047 |
| **Z-Score Baseline (Test)** | 0.9810 | 0.8960 | 0.9366 | 0.9943 | 0.9783 | 0.0019 |
| *Isolation Forest (Val)* | *0.9556* | *0.8613* | *0.9060* | *0.9908* | *0.9462* | *0.0044* |

## 3. Isolation Forest Test Confusion Matrix
| | Predicted Normal | Predicted Anomalous |
| :--- | ---: | ---: |
| **True Normal** | 6,718 | 32 |
| **True Anomalous** | 104 | 646 |

## 4. Per-Anomaly-Type Test Recall
| Scenario | Support | IF Detected | IF Recall | Baseline Recall |
| :--- | ---: | ---: | ---: | ---: |
| `cpu_saturation` | 150 | 149 | 0.9933 | 1.0000 |
| `memory_leak` | 150 | 54 | 0.3600 | 0.4800 |
| `disk_exhaustion` | 150 | 150 | 1.0000 | 1.0000 |
| `network_congestion` | 150 | 150 | 1.0000 | 1.0000 |
| `application_degradation` | 150 | 143 | 0.9533 | 1.0000 |

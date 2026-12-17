# CloudSentinel AI

**Intelligent Cloud Infrastructure Monitoring and Predictive Failure Detection**

CloudSentinel AI is a modular, production-oriented machine learning and AWS cloud monitoring platform designed to analyze cloud infrastructure telemetry, surface anomalous resource behavior, and generate preventive operational alerts.

## Key Conceptual Distinction

- **Anomaly Detection (Unsupervised):** Identifies telemetry windows that deviate from baseline infrastructure behavior (e.g., via Isolation Forest on CPU, memory, disk I/O, and network features). An anomaly score indicates unusual behavior, **not** a guaranteed outage.
- **Validated Failure Prediction (Supervised / Calibrated):** Requires historical labeled incident windows and lead-time evaluation (precision/recall, false-alert rate, time-to-failure lead time) before claiming predictive failure capability.

## Technology Stack

- **Machine Learning:** Python, NumPy, Pandas, Scikit-learn (Isolation Forest), Joblib, Matplotlib
- **Backend:** FastAPI, Pydantic
- **Frontend:** React, TypeScript, Recharts
- **Cloud (AWS):** EC2, CloudWatch, Lambda, S3, DynamoDB, SNS, EventBridge, API Gateway
- **DevOps & IaC:** GitHub Actions, Docker, Terraform
- **Testing:** Pytest

## Project Structure

```text
CloudSentinel-AI/
├── src/cloudsentinel/     # Core Python package (config, ingestion, features, models, alerting)
├── api/                   # FastAPI backend service (upcoming)
├── frontend/              # React + TypeScript + Recharts dashboard (upcoming)
├── infra/                 # Terraform IaC & AWS Lambda handlers (upcoming)
├── data/                  # Local raw and processed telemetry datasets (gitignored)
├── artifacts/models/      # Serialized model artifacts (gitignored)
├── scripts/               # Utility and environment verification scripts
├── tests/                 # Pytest test suite
├── .github/workflows/     # CI/CD workflows (upcoming)
├── .env.example           # Non-secret environment configuration template
├── requirements.txt       # Pinned Python dependencies
├── PROJECT_CONTEXT.md     # Living architectural & roadmap context
└── README.md
```

## Local Setup & Dataset Pipeline

1. Create and activate the virtual environment (Python 3.12):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If `python` resolves to a Windows Store alias, invoke your Python 3.12 executable directly.)*
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Configure local environment variables from the template:
   ```powershell
   Copy-Item .env.example .env
   ```
4. Verify the environment:
   ```powershell
   .\.venv\Scripts\python.exe scripts\verify_env.py
   ```
5. Build and validate the Phase 2 synthetic telemetry dataset (`50,000` UTC records across `5` simulated EC2 instances, seed `42`):
   ```powershell
   .\.venv\Scripts\python.exe scripts\build_dataset.py
   ```
   - Raw output: `data/raw/cloud_telemetry.csv`
   - Chronological splits: `data/processed/train.csv`, `val.csv`, `test.csv`, `train_normal.csv`, and leakage-free `train_normal_features.csv`
   - EDA plots & quality report: `artifacts/reports/`
6. Train, tune (on `val` only), and evaluate the Phase 3 Isolation Forest pipeline and threshold baseline:
   ```powershell
   .\.venv\Scripts\python.exe scripts\train_model.py
   ```
   - Serialized pipeline & metadata: `artifacts/models/isolation_forest_pipeline.joblib`, `baseline_threshold.joblib`, `model_metadata.json`
   - Evaluation plots & reports: `artifacts/reports/model_evaluation_report.{json,md}` and `eval_*.png`
7. Start the Phase 4 FastAPI backend locally:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
   ```
   - Swagger UI: `http://127.0.0.1:8000/docs`
   - Endpoints: `GET /health`, `GET /api/v1/model/info`, `GET /api/v1/model/metrics`, `POST /api/v1/predict`, `POST /api/v1/predict/batch`
8. Run the Phase 5A mock telemetry inference demo (zero AWS calls or charges):
   ```powershell
   .\.venv\Scripts\python.exe scripts\collect_telemetry_demo.py
   ```
   - Detailed AWS Console setup, IAM policies, training-serving skew notes, cost drivers, and cleanup steps: [docs/AWS_SETUP_GUIDE.md](docs/AWS_SETUP_GUIDE.md)
   - Least-privilege IAM & CloudWatch templates: `infra/aws/`
9. Run the full test suite:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

## Development Roadmap

- **Phase 1 (Completed):** Workspace setup, Git initialization, Python environment, project skeleton, documentation, and verification script.
- **Phase 2 (Completed):** Reproducible synthetic telemetry generator (50k records, 5 EC2 instances, 5 anomaly scenarios), schema/integrity validation, incident-safe chronological splits, leakage guards, EDA plots, and dataset quality report.
- **Phase 3 (Completed):** Causal per-instance feature engineering (53 features), normal-only Isolation Forest (`random_state=42`) & z-score baseline, validation-only tuning, held-out test evaluation, Joblib/JSON serialization, and reusable batch/single-record predictor.
- **Phase 4 (Completed):** Modular FastAPI backend (`api/`) with Pydantic v2 validation, startup artifact loading, dual-engine inference (`IsolationForest` + `ZScoreThresholdBaseline`) with agreement reporting, restricted CORS, structured JSON logging, Swagger UI, and `TestClient` tests.
- **Phase 5A (Completed):** AWS Boto3/Botocore CloudWatch telemetry collector (`mock` default mode + `aws` mode), native EC2 vs. CloudWatch Agent vs. custom application metric contracts, `Bytes`-to-Mbps & 1-minute consecutive-window validation, least-privilege IAM & agent templates (`infra/aws/`), AWS Console/skew/cleanup guide, and mocked AWS unit tests.
- **Phase 5B (Next):** React + TypeScript + Recharts observability dashboard (and/or optional AWS deployment steps upon explicit approval).
- **Phase 6:** Terraform AWS IaC, Docker, and GitHub Actions CI/CD.


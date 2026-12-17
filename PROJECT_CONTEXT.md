# PROJECT_CONTEXT.md — CloudSentinel AI

## 1. Project Objective

Build a production-oriented machine learning and AWS cloud monitoring platform (**CloudSentinel AI**) that ingests infrastructure telemetry, detects behavioral anomalies, identifies potential failure indicators, and triggers preventive alerts.

## 2. Engineering Rules & Guardrails

- **Modularity:** Keep ingestion, feature engineering, ML modeling, alerting, API, frontend, and IaC strictly decoupled.
- **Security:** Never hardcode credentials, tokens, or account-specific secrets; rely on environment variables and AWS IAM roles.
- **Cloud Safety:** Do not provision AWS resources without explicit user approval.
- **Scientific Rigor:**
  - Never fabricate test results or ML accuracy metrics.
  - Explicitly separate **unsupervised anomaly detection** (unusual telemetry patterns) from **validated failure prediction** (precision/recall/lead-time verified against labeled failure events).

## 3. Architecture Overview

- **Core ML Package (`src/cloudsentinel/`):**
  - `config/` — typed settings and environment loading
  - `ingestion/` — CloudWatch/telemetry readers and schema validation
  - `features/` — rolling-window aggregations, rates of change, and cross-metric features
  - `models/` — Isolation Forest training, scoring, and Joblib serialization
  - `alerting/` — anomaly severity classification and preventive alert formatting
- **API Layer (`api/`):** FastAPI + Pydantic service exposing health, scoring, and telemetry endpoints.
- **Frontend (`frontend/`):** React + TypeScript + Recharts dashboard for time-series visualization, anomaly overlays, and alert feeds.
- **AWS & MLOps (`infra/`, `.github/workflows/`):**
  - EventBridge + Lambda + CloudWatch for scheduled/event-driven telemetry collection and inference
  - S3 for raw/processed datasets and versioned model artifacts
  - DynamoDB for anomaly/alert state persistence
  - SNS for preventive notifications
  - API Gateway + EC2/container runtime as needed, defined via Terraform and CI/CD via GitHub Actions + Docker.

## 4. Key Architectural Decisions

### Phase 1
1. **Src-layout Python package (`src/cloudsentinel/`):** Prevents accidental imports from the repository root and enforces clean package boundaries across tests and API layers.
2. **Unsupervised baseline first (Isolation Forest):** Production infrastructure telemetry rarely starts with abundant labeled failure datasets; an Isolation Forest baseline provides immediate anomaly scoring while establishing the telemetry pipeline required for future supervised failure-prediction validation.
3. **Configuration via `.env.example`:** Establishes clear environment contracts early without coupling to hardcoded paths or AWS credentials.

### Phase 2
1. **Strict feature vs. evaluation separation (`ingestion/schema.py` & `features/dataset_splitter.py`):** `FEATURE_COLUMNS` contains only the 8 numeric telemetry metrics; `timestamp`, `instance_id`, `anomaly_label`, `anomaly_type`, and `incident_id` are explicitly excluded from model inputs to prevent label and identifier leakage.
2. **Incident-safe chronological splitting:** Time-ordered splits (`70% / 15% / 15%`) enforce `train < val < test` timestamps and snap boundaries if needed so no `incident_id` spans across splits, while isolating a `train_normal` subset (`31,500` normal rows) for unsupervised Isolation Forest training.
3. **CSV storage without extra binary dependencies:** Raw and processed splits use CSV alongside JSON/Markdown quality reports and Matplotlib (`Agg`) EDA plots under `artifacts/reports/`, avoiding unnecessary dependencies such as `pyarrow`.

### Phase 3
1. **Causal per-instance temporal features (`features/engineering.py`):** Computes rolling means (`5`, `15`), rolling std (`15`), `diff_1`/`diff_5` rates of change, and 5 cross-metric features (`53` total features) strictly per `instance_id` using current and past observations only (`history_df` warm-start supported without future leakage).
2. **Validation-only tuning & score convention (`models/trainer.py`, `models/evaluation.py`):** `StandardScaler` + `IsolationForest(random_state=42)` is fit exclusively on `train_normal` (`31,500` rows); hyperparameters (`n_estimators`, `max_samples`, `max_features`) and threshold (`anomaly_score = -decision_function(X)`) are selected strictly on `val` (`FPR <= 0.05`) and evaluated once on held-out `test`. Scores measure unsupervised behavioral deviation on synthetic data, **not** failure probabilities or real-world failure prediction.
3. **Unified batch & single-record inference (`models/predictor.py`):** `AnomalyPredictor` validates schemas/bounds and routes `predict_single` (requiring `14` prior observations for the target `instance_id`) through the same causal feature + scoring path as `predict_batch`, returning `anomaly_score`, `is_anomaly`, `severity`, and top-3 scaler-standardized `contributing_metrics`.

### Phase 4
1. **Modular FastAPI architecture (`api/`):** Decoupled configuration (`api/config.py`), structured JSON logging (`api/logging_config.py`), Pydantic v2 validation schemas (`api/schemas.py`), inference orchestration (`api/services/inference.py`), and routers (`api/routers/{health,model,predict}.py`).
2. **Startup artifact loading & zero preprocessing duplication:** `lifespan` loads `isolation_forest_pipeline.joblib`, `baseline_threshold.joblib`, and `model_metadata.json` once into `app.state.inference_service`, delegating feature engineering and scoring directly to `AnomalyPredictor` and `ZScoreThresholdBaseline`.
3. **Independent dual-engine reporting & input guards:** `POST /api/v1/predict` enforces `14` chronological prior observations for the target `instance_id`; `POST /api/v1/predict/batch` enforces `API_MAX_BATCH_SIZE` (`413` on overflow) and per-instance chronological ordering. Both engines' scores, severities, and contributors are returned alongside `engines_agree` and `agreement_status` without claiming combined accuracy gains or failure probabilities.

### Phase 5A
1. **Standard AWS credential provider chain (`config/aws_config.py`):** Uses `boto3.session.Session` + `botocore.config.Config` (standard retries and explicit timeouts) without hardcoded access keys or secrets, defaulting to `TELEMETRY_MODE=mock` for zero-cost local development.
2. **Explicit CloudWatch metric separation & normalization (`ingestion/cloudwatch_metrics.py`, `ingestion/cloudwatch_collector.py`):** Separates native `AWS/EC2` (`CPUUtilization` Avg, `NetworkIn`/`NetworkOut` Sum converted from Bytes to Mbps) from `CWAgent` (`mem_used_percent`, `disk_used_percent` Avg) and `CloudSentinel/Application` (`ResponseLatencyMs` Avg, `ErrorRatePercent` Avg, `RequestCount` Sum). Enforces >= 15 consecutive 1-minute UTC observations, handles `NextToken` pagination and `PartialData`, and rejects missing metrics or irregular intervals rather than fabricating values.
3. **Training-serving skew awareness (`docs/AWS_SETUP_GUIDE.md`, `infra/aws/`):** Real AWS telemetry predictions remain experimental until recalibrated on real normal baselines; synthetic evaluation metrics (`IF` F1 `0.9048`, `ZScore` F1 `0.9366`) do not represent real-world accuracy. Least-privilege IAM and CloudWatch Agent templates are stored under `infra/aws/` without provisioning any AWS resources.

## 5. Development Roadmap & Status

| Phase | Scope | Status |
| :--- | :--- | :--- |
| **Phase 1** | Workspace structure, Git init, Python `.venv`, core ML/test deps, docs, env verification | **Completed** |
| **Phase 2** | Synthetic telemetry generator (50k UTC rows, 5 instances, 5 scenarios), validator, chronological incident-safe splits, EDA & quality report | **Completed** |
| **Phase 3** | Causal feature engineering, normal-only Isolation Forest & baseline, val-only tuning, held-out test eval, Joblib/JSON export, reusable predictor | **Completed** |
| **Phase 4** | FastAPI inference & monitoring API, Pydantic v2 validation, dual-engine responses, Swagger UI, structured logging, Pytest `TestClient` suite | **Completed** |
| **Phase 5A** | Boto3/Botocore CloudWatch telemetry collector, mock mode, unit normalization, 15-min consecutive validation, IAM/agent templates, mocked tests | **Completed** |
| **Phase 5B** | React + TypeScript + Recharts monitoring UI | Pending |
| **Phase 6** | Terraform AWS IaC, Docker, and GitHub Actions CI/CD | Pending |

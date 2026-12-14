"""Phase 4 FastAPI backend tests using FastAPI TestClient."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from api.config import ApiSettings
from api.main import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client() -> TestClient:
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def test_split_df() -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test.csv")


def _row_to_payload(row: pd.Series) -> dict[str, object]:
    return {
        "timestamp": str(row["timestamp"]),
        "instance_id": str(row["instance_id"]),
        "cpu_utilization_pct": float(row["cpu_utilization_pct"]),
        "memory_utilization_pct": float(row["memory_utilization_pct"]),
        "disk_utilization_pct": float(row["disk_utilization_pct"]),
        "network_in_mbps": float(row["network_in_mbps"]),
        "network_out_mbps": float(row["network_out_mbps"]),
        "response_latency_ms": float(row["response_latency_ms"]),
        "error_rate_pct": float(row["error_rate_pct"]),
        "request_count": int(row["request_count"]),
    }


def test_health_and_docs_endpoints(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["artifacts_loaded"] is True
    assert body["model_name"] == "CloudSentinel-IsolationForest"
    assert body["model_version"] == "1.0.0"
    assert body["engines"] == ["isolation_forest", "zscore_baseline"]

    assert client.get("/docs").status_code == 200
    openapi = client.get("/openapi.json")
    assert openapi.status_code == 200
    assert "/api/v1/predict" in openapi.json()["paths"]


def test_health_degraded_when_artifacts_unloaded() -> None:
    app = create_app()
    with TestClient(app) as local_client:
        app.state.inference_service = None
        resp = local_client.get("/health")
        assert resp.status_code == 503
        assert resp.json()["status"] == "degraded"
        assert resp.json()["artifacts_loaded"] is False


def test_model_info_and_metrics_endpoints(client: TestClient) -> None:
    info_resp = client.get("/api/v1/model/info")
    assert info_resp.status_code == 200
    info = info_resp.json()
    assert info["model_version"] == "1.0.0"
    assert info["required_history_records"] == 15
    assert info["engineered_feature_count"] == 53
    assert info["isolation_forest_threshold"] == pytest.approx(0.094476)
    assert info["zscore_baseline_threshold"] == pytest.approx(4.942045)
    assert "not calibrated failure probabilities" in info["disclaimer"]

    metrics_resp = client.get("/api/v1/model/metrics")
    assert metrics_resp.status_code == 200
    metrics = metrics_resp.json()
    assert metrics["isolation_forest"]["test"]["f1"] == pytest.approx(0.904762)
    assert metrics["zscore_baseline"]["test"]["f1"] == pytest.approx(0.936585)


def test_single_predict_normal_and_anomalous_consistency(
    client: TestClient, test_split_df: pd.DataFrame
) -> None:
    cpu_inst = sorted(
        test_split_df.loc[
            test_split_df["anomaly_type"] == "cpu_saturation", "instance_id"
        ].unique()
    )[0]
    inst_df = (
        test_split_df[test_split_df["instance_id"] == cpu_inst]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # Normal point with 14 prior observations
    normal_idx = 20
    assert inst_df.loc[normal_idx, "anomaly_label"] == 0
    normal_payload = {
        "record": _row_to_payload(inst_df.iloc[normal_idx]),
        "history": [_row_to_payload(inst_df.iloc[i]) for i in range(normal_idx - 14, normal_idx)],
        "top_k_contributors": 3,
    }
    resp_norm = client.post("/api/v1/predict", json=normal_payload)
    assert resp_norm.status_code == 200
    norm_body = resp_norm.json()
    assert norm_body["model_version"] == "1.0.0"
    assert norm_body["isolation_forest"]["is_anomaly"] is False
    assert norm_body["zscore_baseline"]["is_anomaly"] is False
    assert norm_body["engines_agree"] is True
    assert norm_body["agreement_status"] == "both_normal"
    assert len(norm_body["isolation_forest"]["contributing_metrics"]) == 3
    assert len(norm_body["zscore_baseline"]["contributing_metrics"]) == 3

    # Clear CPU saturation point from test split
    cpu_anom_indices = [
        i for i in inst_df.index[inst_df["anomaly_type"] == "cpu_saturation"].tolist() if i >= 20
    ]
    assert cpu_anom_indices
    target_idx = cpu_anom_indices[min(20, len(cpu_anom_indices) - 1)]
    anom_payload = {
        "record": _row_to_payload(inst_df.iloc[target_idx]),
        "history": [_row_to_payload(inst_df.iloc[i]) for i in range(target_idx - 14, target_idx)],
        "top_k_contributors": 3,
    }
    resp_anom = client.post("/api/v1/predict", json=anom_payload)
    assert resp_anom.status_code == 200
    anom_body = resp_anom.json()
    assert anom_body["isolation_forest"]["is_anomaly"] is True
    assert anom_body["zscore_baseline"]["is_anomaly"] is True
    assert anom_body["agreement_status"] == "both_anomalous"
    assert anom_body["isolation_forest"]["severity"] in {"low", "medium", "high", "critical"}

    # Verify API Isolation Forest score matches core AnomalyPredictor directly
    service = client.app.state.inference_service
    direct_res = service.if_predictor.predict_single(
        _row_to_payload(inst_df.iloc[target_idx]),
        pd.DataFrame([_row_to_payload(inst_df.iloc[i]) for i in range(target_idx - 14, target_idx)]),
    )
    assert anom_body["isolation_forest"]["anomaly_score"] == direct_res.anomaly_score


def test_batch_predict_and_limit_enforcement(test_split_df: pd.DataFrame) -> None:
    insts = sorted(test_split_df["instance_id"].unique())[:2]
    subset = (
        test_split_df[test_split_df["instance_id"].isin(insts)]
        .sort_values(["instance_id", "timestamp"])
        .groupby("instance_id")
        .head(15)
    )
    records = [_row_to_payload(row) for _, row in subset.iterrows()]

    with TestClient(create_app()) as local_client:
        resp = local_client.post("/api/v1/predict/batch", json={"records": records})
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_records"] == 30
        assert len(body["predictions"]) == 30
        assert body["agreement_count"] == sum(
            1 for item in body["predictions"] if item["engines_agree"]
        )

    # Custom max_batch_size enforcement
    limited_app = create_app(ApiSettings(max_batch_size=5))
    with TestClient(limited_app) as limited_client:
        resp_too_large = limited_client.post(
            "/api/v1/predict/batch", json={"records": records[:6]}
        )
        assert resp_too_large.status_code == 413
        assert resp_too_large.json()["error"] == "batch_limit_exceeded"


def test_validation_errors_and_restricted_cors(
    client: TestClient, test_split_df: pd.DataFrame
) -> None:
    inst_df = (
        test_split_df[test_split_df["instance_id"] == sorted(test_split_df["instance_id"].unique())[0]]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    base_history = [_row_to_payload(inst_df.iloc[i]) for i in range(14)]
    target_rec = _row_to_payload(inst_df.iloc[14])

    # 1. Insufficient history (< 14)
    assert (
        client.post(
            "/api/v1/predict",
            json={"record": target_rec, "history": base_history[:13]},
        ).status_code
        == 422
    )

    # 2. Mismatched instance_id in history
    bad_inst_hist = [dict(item) for item in base_history]
    bad_inst_hist[0]["instance_id"] = "i-other-instance"
    assert (
        client.post(
            "/api/v1/predict",
            json={"record": target_rec, "history": bad_inst_hist},
        ).status_code
        == 422
    )

    # 3. Out-of-order timestamps in batch
    out_of_order = [base_history[1], base_history[0]]
    assert (
        client.post("/api/v1/predict/batch", json={"records": out_of_order}).status_code
        == 422
    )

    # 4. Naive (non-UTC) timestamp
    naive_rec = dict(target_rec)
    naive_rec["timestamp"] = "2026-01-07T10:14:00"
    assert (
        client.post("/api/v1/predict/batch", json={"records": [naive_rec]}).status_code
        == 422
    )

    # 5. Out-of-range metric & extra forbidden field
    bad_metric = dict(target_rec)
    bad_metric["cpu_utilization_pct"] = 105.0
    assert (
        client.post("/api/v1/predict/batch", json={"records": [bad_metric]}).status_code
        == 422
    )

    leaked_rec = dict(target_rec)
    leaked_rec["anomaly_label"] = 1
    assert (
        client.post("/api/v1/predict/batch", json={"records": [leaked_rec]}).status_code
        == 422
    )

    # 6. Restricted CORS
    allowed = client.options(
        "/health",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
    )
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"

    blocked = client.options(
        "/health",
        headers={"Origin": "https://untrusted.example.com", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in blocked.headers


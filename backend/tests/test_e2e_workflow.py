"""Phase 11 — End-to-end workflow test (master prompt workflows 1–6 in one run).
1) Create project → 2) Upload dataset → 3) Profile/EDA → 4) Preprocess →
5) Train → 6) Evaluate → 7) Explain → 8) Registry → 9) Deployment package →
10) Generated API predicts. Plus the assistant drives the same flow.
Every assertion is on REAL computed values, nothing mocked except the LLM
(the assistant runs in rule-based mode without a Gemini key).
"""
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import httpx
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app, raise_server_exceptions=False)
http = httpx.Client(trust_env=False, timeout=10)
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "samples" / "churn_sample.csv"


def test_full_workflow_end_to_end():
    # 1) Project
    r = client.post("/api/v1/projects", json={"name": "E2E Project"})
    assert r.status_code == 201
    pid = r.json()["id"]
    # 2) Upload
    with SAMPLE.open("rb") as f:
        r = client.post("/api/v1/datasets/upload", data={"project_id": pid}, files={"file": ("churn_sample.csv", f, "text/csv")})
    assert r.status_code == 201, r.text
    ds_id = r.json()["id"]
    assert r.json()["rows"] == 122
    # 3) Profile / EDA
    r = client.get(f"/api/v1/datasets/{ds_id}/profile")
    assert r.status_code == 200
    assert r.json()["shape"]["rows"] == 122
    assert r.json()["duplicate_rows"] == 2
    # 4) Preprocess
    r = client.post(f"/api/v1/datasets/{ds_id}/preprocess", json={
        "target_column": "churned", "task": "classification", "test_size": 0.2, "random_state": 42,
        "stratify": True, "drop_duplicates": True, "outlier_handling": "none",
        "numeric_impute": "median", "numeric_scaling": "standard", "categorical_encoding": "onehot",
        "feature_selection": "none",
    })
    assert r.status_code == 200, r.text
    assert r.json()["summary"]["train_rows"] == 96
    assert r.json()["summary"]["test_rows"] == 24
    # 5) Train
    r = client.post(f"/api/v1/datasets/{ds_id}/train", json={
        "task": "classification", "models": ["logistic_regression", "random_forest"],
        "cv_folds": 3, "search": "none", "random_state": 42,
    })
    assert r.status_code == 200, r.text
    exp_id = r.json()["experiment_id"]
    assert r.json()["best_model"] in ("logistic_regression", "random_forest")
    # 6) Evaluate
    r = client.get(f"/api/v1/experiments/{exp_id}/evaluation?metric=f1")
    assert r.status_code == 200, r.text
    for ev in r.json()["evaluations"]:
        assert sum(sum(row) for row in ev["confusion_matrix"]["matrix"]) == 24
    # 7) Explain
    r = client.get(f"/api/v1/experiments/{exp_id}/explain?model=logistic_regression")
    assert r.status_code == 200, r.text
    assert len(r.json()["permutation_importance"]) == 6
    # 8) Registry
    models = client.get("/api/v1/registry/models").json()
    assert len(models) >= 2
    art_id = models[0]["id"]
    # 9) Deployment package
    r = client.post(f"/api/v1/deployment/package/{art_id}")
    assert r.status_code == 200, r.text
    # 10) Generated API predicts on a real raw row
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "pkg.zip"
        zip_path.write_bytes(client.get(f"/api/v1/deployment/package/{art_id}/download").content)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(tmp)
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--port", "8013", "--host", "127.0.0.1"],
                                cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for _ in range(30):
                try:
                    if http.get("http://127.0.0.1:8013/health").status_code == 200:
                        break
                except Exception:
                    time.sleep(0.5)
            row = pd.read_csv(SAMPLE).dropna(subset=["age", "monthly_spend", "tenure_months", "plan"]).iloc[0]
            r = http.post("http://127.0.0.1:8013/predict", json={"features": {
                "age": float(row["age"]), "monthly_spend": float(row["monthly_spend"]),
                "tenure_months": float(row["tenure_months"]), "plan": str(row["plan"])}})
            assert r.status_code == 200, r.text
            assert r.json()["prediction"] in (0, 1)
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    # 11) Assistant drives the same dataset (rule-based, no Gemini key)
    r = client.post("/api/v1/assistant/chat", json={"message": "evaluate", "dataset_id": ds_id, "project_id": pid})
    assert r.status_code == 200, r.text
    assert r.json()["intent"] == "evaluate"

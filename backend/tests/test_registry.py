from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app, raise_server_exceptions=False)
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "samples" / "churn_sample.csv"


def _trained():
    r = client.post("/api/v1/projects", json={"name": "Registry Test Project"})
    pid = r.json()["id"]
    with SAMPLE.open("rb") as f:
        r = client.post("/api/v1/datasets/upload", data={"project_id": pid}, files={"file": ("churn_sample.csv", f, "text/csv")})
    ds_id = r.json()["id"]
    client.post(f"/api/v1/datasets/{ds_id}/preprocess", json={
        "target_column": "churned", "task": "classification", "test_size": 0.2, "random_state": 42,
        "stratify": True, "drop_duplicates": True, "outlier_handling": "none",
        "numeric_impute": "median", "numeric_scaling": "standard", "categorical_encoding": "onehot",
        "feature_selection": "none",
    })
    r = client.post(f"/api/v1/datasets/{ds_id}/train", json={
        "task": "classification", "models": ["logistic_regression", "random_forest"],
        "cv_folds": 3, "search": "none", "random_state": 42,
    })
    assert r.status_code == 200, r.text
    return r.json()["experiment_id"]


def test_registry_lists_models_with_metrics():
    exp_id = _trained()
    r = client.get("/api/v1/registry/models")
    assert r.status_code == 200, r.text
    # Scope to this test's own experiment: other tests (e.g. dataset deletes)
    # may leave registry rows whose dataset was deleted (dataset: null).
    models = [m for m in r.json() if m["experiment_id"] == exp_id]
    assert len(models) >= 2
    names = {m["name"] for m in models}
    assert "logistic_regression" in names and "random_forest" in names
    for m in models:
        assert m["version"].startswith("v")
        assert m["stage"] == "registered"
        assert "f1" in m["metrics"]
        assert m["dataset"] == "churn_sample.csv"
        assert m["experiment_id"]


def test_registry_stage_and_download():
    _trained()
    models = client.get("/api/v1/registry/models").json()
    art = models[0]
    r = client.post(f"/api/v1/registry/models/{art['id']}/stage", json={"stage": "production"})
    assert r.status_code == 200, r.text
    assert r.json()["stage"] == "production"
    r = client.get(f"/api/v1/registry/models/{art['id']}")
    assert r.status_code == 200
    assert len(r.json()["history"]) >= 1
    r = client.get(f"/api/v1/registry/models/{art['id']}/download")
    assert r.status_code == 200, r.text
    assert len(r.content) > 100  # real joblib bytes
    r = client.post("/api/v1/registry/models/does-not-exist/stage", json={"stage": "production"})
    assert r.status_code == 404


def test_mlflow_status():
    r = client.get("/api/v1/registry/mlflow-status")
    assert r.status_code == 200
    assert r.json()["available"] is True
    assert "mlruns" in r.json()["tracking_uri"]

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app, raise_server_exceptions=False)
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "samples" / "churn_sample.csv"


def _prep_dataset(target: str, task: str):
    r = client.post("/api/v1/projects", json={"name": f"Train Test {task}"})
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    with SAMPLE.open("rb") as f:
        r = client.post("/api/v1/datasets/upload", data={"project_id": pid}, files={"file": ("churn_sample.csv", f, "text/csv")})
    assert r.status_code == 201, r.text
    ds_id = r.json()["id"]
    r = client.post(f"/api/v1/datasets/{ds_id}/preprocess", json={
        "target_column": target, "task": task, "test_size": 0.2, "random_state": 42,
        "stratify": task == "classification", "drop_duplicates": True, "outlier_handling": "none",
        "numeric_impute": "median", "numeric_scaling": "standard", "categorical_encoding": "onehot",
        "feature_selection": "none",
    })
    assert r.status_code == 200, r.text
    return ds_id


def test_train_classification():
    ds_id = _prep_dataset("churned", "classification")
    r = client.post(f"/api/v1/datasets/{ds_id}/train", json={
        "task": "classification", "models": ["logistic_regression", "decision_tree"],
        "cv_folds": 3, "search": "none", "random_state": 42,
    })
    assert r.status_code == 200, r.text
    data = r.json()
    assert len(data["results"]) == 2
    assert data["best_model"] in ("logistic_regression", "decision_tree")
    for res in data["results"]:
        m = res["test_metrics"]
        assert 0.0 <= m["accuracy"] <= 1.0
        assert 0.0 <= m["f1"] <= 1.0
        assert 0.0 <= res["cv_mean"] <= 1.0
    # Model artifacts saved
    from app.core.config import settings
    model_dir = Path(settings.storage_path) / "models" / data["experiment_id"]
    assert (model_dir / "logistic_regression.joblib").exists()
    assert (model_dir / "decision_tree.joblib").exists()


def test_train_regression_and_search():
    ds_id = _prep_dataset("monthly_spend", "regression")
    r = client.post(f"/api/v1/datasets/{ds_id}/train", json={
        "task": "regression", "models": ["linear_regression", "ridge"],
        "cv_folds": 3, "search": "random", "random_state": 42,
    })
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["best_metric"] == "r2"
    for res in data["results"]:
        assert "rmse" in res["test_metrics"]
        assert "r2" in res["test_metrics"]
    ridge = [x for x in data["results"] if x["model"] == "ridge"][0]
    assert ridge["best_params"] is not None and "alpha" in ridge["best_params"]


def test_train_requires_preprocessing():
    r = client.post("/api/v1/projects", json={"name": "No Prep Project"})
    pid = r.json()["id"]
    with SAMPLE.open("rb") as f:
        r = client.post("/api/v1/datasets/upload", data={"project_id": pid}, files={"file": ("churn_sample.csv", f, "text/csv")})
    ds_id = r.json()["id"]
    r = client.post(f"/api/v1/datasets/{ds_id}/train", json={"task": "classification", "models": ["logistic_regression"]})
    assert r.status_code == 409


def test_list_models():
    r = client.get("/api/v1/datasets/training/models?task=classification")
    assert r.status_code == 200
    assert "logistic_regression" in r.json()["models"]
    assert r.json()["models"]["xgboost"]["available"] is True  # installed Nov 2026 (smart features)

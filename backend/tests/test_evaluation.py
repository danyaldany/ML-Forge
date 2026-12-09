from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app, raise_server_exceptions=False)
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "samples" / "churn_sample.csv"


def _trained_experiment():
    r = client.post("/api/v1/projects", json={"name": "Eval Test Project"})
    pid = r.json()["id"]
    with SAMPLE.open("rb") as f:
        r = client.post("/api/v1/datasets/upload", data={"project_id": pid}, files={"file": ("churn_sample.csv", f, "text/csv")})
    ds_id = r.json()["id"]
    r = client.post(f"/api/v1/datasets/{ds_id}/preprocess", json={
        "target_column": "churned", "task": "classification", "test_size": 0.2, "random_state": 42,
        "stratify": True, "drop_duplicates": True, "outlier_handling": "none",
        "numeric_impute": "median", "numeric_scaling": "standard", "categorical_encoding": "onehot",
        "feature_selection": "none",
    })
    assert r.status_code == 200, r.text
    r = client.post(f"/api/v1/datasets/{ds_id}/train", json={
        "task": "classification", "models": ["logistic_regression", "random_forest"],
        "cv_folds": 3, "search": "none", "random_state": 42,
    })
    assert r.status_code == 200, r.text
    return r.json()["experiment_id"]


def test_evaluation():
    exp_id = _trained_experiment()
    r = client.get(f"/api/v1/experiments/{exp_id}/evaluation?metric=f1")
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["best_model"] in ("logistic_regression", "random_forest")
    assert "universally best nahi" in data["recommendation"]
    for ev in data["evaluations"]:
        cm = ev["confusion_matrix"]
        # Confusion matrix must sum to test rows (24)
        assert sum(sum(row) for row in cm["matrix"]) == 24, cm
        assert cm["total"] == 24
        assert "0" in ev["classification_report"] and "1" in ev["classification_report"]
        assert "overfitting" in ev and "note" in ev["overfitting"]


def test_explain():
    exp_id = _trained_experiment()
    r = client.get(f"/api/v1/experiments/{exp_id}/explain?model=random_forest")
    assert r.status_code == 200, r.text
    data = r.json()
    assert len(data["permutation_importance"]) == 6
    assert data["native_importance"] is not None
    # SHAP IS installed now (smart features, Nov 2026) — real values, not a fallback note
    assert data["shap"]["available"] is True
    assert len(data["shap"]["mean_abs_shap"]) == 6
    assert all(v["importance"] >= 0 for v in data["shap"]["mean_abs_shap"])

    r = client.get(f"/api/v1/experiments/{exp_id}/explain/prediction?model=logistic_regression&row_index=0")
    assert r.status_code == 200, r.text
    pred = r.json()
    assert pred["prediction"] in (0, 1)
    assert "actual" in pred
    assert len(pred["contributions"]) == 6
    # SHAP is installed now (smart features, Nov 2026) — the per-row
    # explanation is SHAP, not the old exact-linear fallback.
    assert "SHAP" in pred["method"]


def test_experiments_list():
    exp_id = _trained_experiment()
    r = client.get("/api/v1/experiments")
    assert r.status_code == 200
    assert any(e["id"] == exp_id for e in r.json())

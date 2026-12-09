"""Delete endpoints — projects, datasets, experiments, registry models.

Each delete must remove the DB row(s) AND the stored files, and a second
delete of the same id must 404. Project delete cascades to everything under
it (datasets, experiments, registered models, files).
"""
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app

client = TestClient(app, raise_server_exceptions=False)
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "samples" / "churn_sample.csv"
STORAGE = Path(settings.storage_path)


def _trained(name: str) -> dict:
    r = client.post("/api/v1/projects", json={"name": name})
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    with SAMPLE.open("rb") as f:
        r = client.post("/api/v1/datasets/upload", data={"project_id": pid},
                        files={"file": ("churn_sample.csv", f, "text/csv")})
    assert r.status_code == 201, r.text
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
    return {"project_id": pid, "dataset_id": ds_id, "experiment_id": r.json()["experiment_id"]}


def test_delete_model_artifact_removes_row_and_file():
    ctx = _trained("Delete Model Test")
    models = client.get("/api/v1/registry/models").json()
    art = next(m for m in models if m["experiment_id"] == ctx["experiment_id"])
    assert Path(art["file_path"]).exists()

    r = client.delete(f"/api/v1/registry/models/{art['id']}")
    assert r.status_code == 204, r.text
    assert not Path(art["file_path"]).exists()
    remaining = client.get("/api/v1/registry/models").json()
    assert all(m["id"] != art["id"] for m in remaining)

    r = client.delete(f"/api/v1/registry/models/{art['id']}")
    assert r.status_code == 404


def test_delete_experiment_cascades_runs_artifacts_and_files():
    ctx = _trained("Delete Experiment Test")
    model_dir = STORAGE / "models" / ctx["experiment_id"]
    assert model_dir.is_dir()
    assert any(m["experiment_id"] == ctx["experiment_id"] for m in client.get("/api/v1/registry/models").json())

    r = client.delete(f"/api/v1/experiments/{ctx['experiment_id']}")
    assert r.status_code == 204, r.text
    assert not model_dir.exists()
    assert all(e["id"] != ctx["experiment_id"] for e in client.get("/api/v1/experiments").json())
    assert all(m["experiment_id"] != ctx["experiment_id"] for m in client.get("/api/v1/registry/models").json())

    r = client.delete(f"/api/v1/experiments/{ctx['experiment_id']}")
    assert r.status_code == 404


def test_delete_dataset_removes_row_configs_and_storage_dir():
    ctx = _trained("Delete Dataset Test")
    ds_dir = STORAGE / "datasets" / ctx["dataset_id"]
    assert ds_dir.is_dir()
    r = client.get(f"/api/v1/datasets/{ctx['dataset_id']}/preprocess/latest")
    assert r.status_code == 200, r.text

    r = client.delete(f"/api/v1/datasets/{ctx['dataset_id']}")
    assert r.status_code == 204, r.text
    assert not ds_dir.exists()
    assert client.get(f"/api/v1/datasets/{ctx['dataset_id']}").status_code == 404
    assert all(d["id"] != ctx["dataset_id"] for d in client.get("/api/v1/datasets").json())
    assert client.get(f"/api/v1/datasets/{ctx['dataset_id']}/preprocess/latest").status_code == 404

    r = client.delete(f"/api/v1/datasets/{ctx['dataset_id']}")
    assert r.status_code == 404


def test_delete_project_cascades_everything():
    ctx = _trained("Delete Project Test")
    ds_dir = STORAGE / "datasets" / ctx["dataset_id"]
    model_dir = STORAGE / "models" / ctx["experiment_id"]
    assert ds_dir.is_dir() and model_dir.is_dir()

    r = client.delete(f"/api/v1/projects/{ctx['project_id']}")
    assert r.status_code == 204, r.text
    assert client.get(f"/api/v1/projects/{ctx['project_id']}").status_code == 404
    assert client.get(f"/api/v1/datasets/{ctx['dataset_id']}").status_code == 404
    assert all(e["id"] != ctx["experiment_id"] for e in client.get("/api/v1/experiments").json())
    assert all(m["experiment_id"] != ctx["experiment_id"] for m in client.get("/api/v1/registry/models").json())
    assert not ds_dir.exists()
    assert not model_dir.exists()

    r = client.delete(f"/api/v1/projects/{ctx['project_id']}")
    assert r.status_code == 404


def test_delete_missing_returns_404():
    assert client.delete("/api/v1/projects/does-not-exist").status_code == 404
    assert client.delete("/api/v1/datasets/does-not-exist").status_code == 404
    assert client.delete("/api/v1/experiments/does-not-exist").status_code == 404
    assert client.delete("/api/v1/registry/models/does-not-exist").status_code == 404

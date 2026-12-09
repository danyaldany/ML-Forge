from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app, raise_server_exceptions=False)
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "samples" / "churn_sample.csv"


def _upload_dataset():
    r = client.post("/api/v1/projects", json={"name": "Preprocess Test Project"})
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    with SAMPLE.open("rb") as f:
        r = client.post("/api/v1/datasets/upload", data={"project_id": pid}, files={"file": ("churn_sample.csv", f, "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def test_preprocess_churn_sample():
    ds_id = _upload_dataset()
    r = client.post(f"/api/v1/datasets/{ds_id}/preprocess", json={
        "target_column": "churned", "task": "classification", "test_size": 0.2,
        "random_state": 42, "stratify": True, "drop_duplicates": True,
        "outlier_handling": "none", "numeric_impute": "median",
        "numeric_scaling": "standard", "categorical_encoding": "onehot",
        "feature_selection": "none",
    })
    assert r.status_code == 200, r.text
    s = r.json()["summary"]
    # 122 rows - 2 duplicates = 120; 20% test => 96 train / 24 test
    assert s["rows_before"] == 122
    assert s["duplicates_dropped"] == 2
    assert s["train_rows"] == 96, s
    assert s["test_rows"] == 24, s
    assert s["stratified"] is True
    # 3 numeric + 3 one-hot plan values = 6 features
    assert s["n_features"] == 6, s
    assert "leakage_note" in s

    # Saved splits: no missing values, train numeric columns ~ mean 0 (standard scaling, fit on train)
    from app.core.config import settings
    train = pd.read_csv(Path(settings.storage_path) / "preprocessed" / ds_id / "train.csv")
    test = pd.read_csv(Path(settings.storage_path) / "preprocessed" / ds_id / "test.csv")
    assert len(train) == 96 and len(test) == 24
    assert int(train.isna().sum().sum()) == 0
    assert int(test.isna().sum().sum()) == 0
    # StandardScaler on train => train numeric means ~0 (one-hot cols are 0/1, excluded here)
    for col in ["num__age", "num__monthly_spend", "num__tenure_months"]:
        assert abs(float(train[col].mean())) < 0.05, (col, train[col].mean())

    r = client.get(f"/api/v1/datasets/{ds_id}/preprocess/latest")
    assert r.status_code == 200
    assert r.json()["summary"]["train_rows"] == 96


def test_preprocess_bad_target():
    ds_id = _upload_dataset()
    r = client.post(f"/api/v1/datasets/{ds_id}/preprocess", json={"target_column": "no_such_column", "task": "classification"})
    assert r.status_code == 400

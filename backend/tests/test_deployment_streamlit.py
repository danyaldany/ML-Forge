"""Deployment package — Streamlit test app (18 Nov 2026).
The generated package must also contain streamlit_app.py: a simple UI that
auto-generates one input widget per feature from the fitted pipeline, so a
user can run it directly and test the model. The FastAPI app is untouched.
`import streamlit` lives inside _run_app() on purpose, so the module (and
predict_row) can be imported and tested without streamlit installed.
"""
import importlib.util
import json
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app, raise_server_exceptions=False)
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "samples" / "churn_sample.csv"


def _generated_artifact_id():
    r = client.post("/api/v1/projects", json={"name": "Streamlit Test Project"})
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
        "task": "classification", "models": ["logistic_regression"],
        "cv_folds": 3, "search": "none", "random_state": 42,
    })
    assert r.status_code == 200, r.text
    models = client.get("/api/v1/registry/models").json()
    assert models, "no registered models"
    art_id = models[0]["id"]
    r = client.post(f"/api/v1/deployment/package/{art_id}")
    assert r.status_code == 200, r.text
    return art_id


def _extracted_package(art_id, tmp):
    zip_path = Path(tmp) / "pkg.zip"
    zip_path.write_bytes(client.get(f"/api/v1/deployment/package/{art_id}/download").content)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp)
    return Path(tmp)


def _load_streamlit_module(pkg_dir):
    spec = importlib.util.spec_from_file_location("pkg_streamlit_app", pkg_dir / "streamlit_app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_package_contains_streamlit_app():
    art_id = _generated_artifact_id()
    with tempfile.TemporaryDirectory() as tmp:
        pkg = _extracted_package(art_id, tmp)
        text = (pkg / "streamlit_app.py").read_text()
        # Model name/version are filled in (not template placeholders)
        assert "logistic_regression" in text
        assert "streamlit_app.py" in (pkg / "README.md").read_text()
        assert "streamlit run streamlit_app.py" in (pkg / "README.md").read_text()
        assert "8501" in (pkg / "README.md").read_text()
        assert "streamlit==1.56.0" in (pkg / "requirements.txt").read_text()
        # FastAPI app is untouched
        assert "/predict" in (pkg / "app.py").read_text()
        assert "FEATURES" in (pkg / "app.py").read_text()
        info = json.loads((pkg / "model_info.json").read_text())
        assert info["features"] == ["age", "monthly_spend", "tenure_months", "plan"]
        assert "dropped_columns" in info


def test_streamlit_app_imports_and_predicts():
    art_id = _generated_artifact_id()
    with tempfile.TemporaryDirectory() as tmp:
        pkg = _extracted_package(art_id, tmp)
        mod = _load_streamlit_module(pkg)
        # Widgets are generated from the fitted pipeline, not hardcoded
        spec = mod.widget_spec()
        assert spec["age"][0] == "number"
        assert spec["monthly_spend"][0] == "number"
        assert spec["tenure_months"][0] == "number"
        assert spec["plan"][0] == "select"
        assert set(spec["plan"][1]) == {"basic", "plus", "premium"}
        # Predict on a REAL churn row through the Streamlit app's own path
        row = pd.read_csv(SAMPLE).dropna(subset=["age", "monthly_spend", "tenure_months", "plan"]).iloc[0]
        values = {"age": float(row["age"]), "monthly_spend": float(row["monthly_spend"]),
                  "tenure_months": float(row["tenure_months"]), "plan": str(row["plan"])}
        result = mod.predict_row(values)
        assert result["prediction"] in (0, 1)
        assert "probabilities" in result
        assert len(result["probabilities"]) == 2
        # Extra columns (e.g. a dropped ID) are ignored, same as app.py
        result2 = mod.predict_row({**values, "customerID": "9999-XXXX"})
        assert result2 == result
        # Missing text / None value does not crash (becomes "" / NaN -> imputed)
        result3 = mod.predict_row({**values, "plan": None})
        assert result3["prediction"] in (0, 1)

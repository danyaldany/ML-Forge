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
# trust_env=False: the sandbox sets http_proxy/no_proxy (with [::1] entries)
# which httpx 0.28.1 mis-parses for localhost URLs. Localhost needs no proxy.
http = httpx.Client(trust_env=False, timeout=10)
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "samples" / "churn_sample.csv"


def _trained_artifact_id():
    r = client.post("/api/v1/projects", json={"name": "Deployment Test Project"})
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
    return models[0]["id"]


def _generated_artifact_id():
    art_id = _trained_artifact_id()
    r = client.post(f"/api/v1/deployment/package/{art_id}")
    assert r.status_code == 200, r.text
    info = r.json()
    assert set(info["files"]) == {"app.py", "streamlit_app.py", "model.joblib", "pipeline.joblib", "model_info.json", "requirements.txt", "Dockerfile", "README.md"}
    assert info["features"] == ["age", "monthly_spend", "tenure_months", "plan"]
    r = client.get(f"/api/v1/deployment/package/{art_id}/download")
    assert r.status_code == 200
    assert len(r.content) > 1000
    return art_id


def test_package_generation_and_contents():
    _generated_artifact_id()


def test_generated_api_actually_predicts():
    art_id = _generated_artifact_id()
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "pkg.zip"
        zip_path.write_bytes(client.get(f"/api/v1/deployment/package/{art_id}/download").content)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(tmp)
        # Run the GENERATED app on a fresh port and predict with a REAL raw row
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--port", "8011", "--host", "127.0.0.1"],
                                cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for _ in range(30):
                try:
                    h = http.get("http://127.0.0.1:8011/health")
                    if h.status_code == 200:
                        break
                except Exception:
                    time.sleep(0.5)
            # First row with no missing values (row 0 has age = NaN in the sample)
            row = pd.read_csv(SAMPLE).dropna(subset=["age", "monthly_spend", "tenure_months", "plan"]).iloc[0]
            features = {"age": float(row["age"]), "monthly_spend": float(row["monthly_spend"]),
                        "tenure_months": float(row["tenure_months"]), "plan": str(row["plan"])}
            r = http.post("http://127.0.0.1:8011/predict", json={"features": features})
            assert r.status_code == 200, r.text
            data = r.json()
            assert data["prediction"] in (0, 1)
            assert "probabilities" in data
            # Missing feature -> honest 400
            r2 = http.post("http://127.0.0.1:8011/predict", json={"features": {"age": 30}})
            assert r2.status_code == 400
        finally:
            proc.terminate()
            proc.wait(timeout=10)


def test_package_404():
    r = client.post("/api/v1/deployment/package/does-not-exist")
    assert r.status_code == 404
    r = client.get("/api/v1/deployment/package/does-not-exist/download")
    assert r.status_code == 404


def test_generated_package_is_ascii_and_compiles():
    """Regression (20 Nov 2026, Windows): the generated app.py docstring had
    an em dash (U+2014). The backend on Windows wrote it with
    Path.write_text() and no encoding, so the locale encoding (cp1252)
    turned it into a single 0x97 byte — and uvicorn then died with
    "SyntaxError: 'utf-8' codec can't decode byte 0x97 in position 24".
    Every generated text file must be pure ASCII, so no editor, locale or
    codepage can ever corrupt it again."""
    art_id = _generated_artifact_id()
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "pkg.zip"
        zip_path.write_bytes(client.get(f"/api/v1/deployment/package/{art_id}/download").content)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(tmp)
        text_files = ["app.py", "streamlit_app.py", "requirements.txt",
                      "Dockerfile", "README.md", "model_info.json"]
        for name in text_files:
            data = (Path(tmp) / name).read_bytes()
            assert all(b < 128 for b in data), f"{name} is not pure ASCII"
            data.decode("utf-8")  # must also decode cleanly as UTF-8
        for name in ("app.py", "streamlit_app.py"):
            compile((Path(tmp) / name).read_text(encoding="utf-8"), name, "exec")

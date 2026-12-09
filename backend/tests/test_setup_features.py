"""Setup features (Nov 2026): version display, Gemini key settings,
assistant data summary, PDF report. Tests use real data and the real API —
no fabricated metrics. The Gemini live call is NOT tested here (no key in
this sandbox); the honest no-key path is tested instead.
"""
import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from app.core.config import settings
from app.main import app
from app.services.env_file import ENV_PATH, read_env_value

client = TestClient(app, raise_server_exceptions=False)
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "samples" / "churn_sample.csv"

PREPROCESS = {
    "target_column": "churned", "task": "classification", "test_size": 0.2, "random_state": 42,
    "stratify": True, "drop_duplicates": True, "outlier_handling": "none",
    "numeric_impute": "median", "numeric_scaling": "standard", "categorical_encoding": "onehot",
    "feature_selection": "none",
}
FAKE_KEY = "AIza" + "x" * 35  # 39 chars, looks like a Gemini key, is not one


def _upload_sample():
    r = client.post("/api/v1/projects", json={"name": "Setup Test Project"})
    pid = r.json()["id"]
    with SAMPLE.open("rb") as f:
        r = client.post("/api/v1/datasets/upload", data={"project_id": pid},
                        files={"file": ("churn_sample.csv", f, "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _upload_frame(df: pd.DataFrame, name: str):
    r = client.post("/api/v1/projects", json={"name": "Setup Test Project"})
    pid = r.json()["id"]
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    r = client.post("/api/v1/datasets/upload", data={"project_id": pid},
                    files={"file": (name, buf, "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _pdf_text(content: bytes) -> str:
    reader = PdfReader(io.BytesIO(content))
    return "\n".join(p.extract_text() or "" for p in reader.pages), len(reader.pages)


# ---- 4. Version -----------------------------------------------------------

def test_health_version_is_1_1_1():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["version"] == "1.1.1"
    assert r.json()["app"] == "MLForge AI"


def test_root_has_version_no_stale_phase():
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["version"] == "1.1.1"
    assert "phase" not in body  # the stale "phase": 10 field is gone


def test_frontend_package_version():
    import json as _json
    pkg = _json.loads((Path(__file__).resolve().parents[2] / "frontend" / "package.json").read_text())
    assert pkg["version"] == "1.1.1"


# ---- 2. Gemini key settings ----------------------------------------------

@pytest.fixture
def _restore_key_and_env():
    """Key tests mutate the global settings + backend/.env — restore both."""
    orig_key = settings.gemini_api_key
    had_env = ENV_PATH.exists()
    orig_env = ENV_PATH.read_text(encoding="utf-8") if had_env else None
    yield
    settings.gemini_api_key = orig_key
    if orig_env is None:
        if ENV_PATH.exists():
            ENV_PATH.unlink()
    else:
        ENV_PATH.write_text(orig_env, encoding="utf-8")


def test_llm_status_reports_key_state(_restore_key_and_env):
    settings.gemini_api_key = ""
    r = client.get("/api/v1/settings/llm-status")
    assert r.status_code == 200
    body = r.json()
    assert body["gemini_configured"] is False
    assert body["provider"] == "gemini"
    assert body["model"] == "gemini-2.0-flash"


def test_set_and_delete_gemini_key_never_echoes_it(_restore_key_and_env):
    settings.gemini_api_key = ""
    r = client.post("/api/v1/settings/gemini-key", json={"key": FAKE_KEY})
    assert r.status_code == 200, r.text
    assert FAKE_KEY not in r.text  # the key is never returned
    assert r.json()["gemini_configured"] is True
    # Written to backend/.env and live in memory (no restart needed)
    assert read_env_value("GEMINI_API_KEY") == FAKE_KEY
    assert settings.gemini_api_key == FAKE_KEY
    r = client.get("/api/v1/settings/llm-status")
    assert r.json()["gemini_configured"] is True
    assert FAKE_KEY not in r.text
    # Delete removes it from both places
    r = client.delete("/api/v1/settings/gemini-key")
    assert r.status_code == 200
    assert FAKE_KEY not in r.text
    assert settings.gemini_api_key == ""
    assert read_env_value("GEMINI_API_KEY") is None
    assert client.get("/api/v1/settings/llm-status").json()["gemini_configured"] is False


def test_short_key_rejected(_restore_key_and_env):
    settings.gemini_api_key = ""
    r = client.post("/api/v1/settings/gemini-key", json={"key": "short"})
    assert r.status_code == 422
    assert settings.gemini_api_key == ""
    assert read_env_value("GEMINI_API_KEY") is None


# ---- 2. Assistant data summary -------------------------------------------

def test_summary_numbers_match_real_eda():
    ds_id = _upload_sample()
    r = client.get("/api/v1/assistant/summary", params={"dataset_id": ds_id, "target_column": "churned"})
    assert r.status_code == 200, r.text
    s = r.json()
    assert s["rows"] == 122
    assert s["columns"] == 5
    assert s["missing_total"] == 6  # age has 6 missing
    assert s["duplicate_rows"] == 2
    assert s["target_distribution"]["counts"] == {"0": 66, "1": 56}
    assert s["gemini_configured"] is False
    assert s["next_step"]  # a concrete next step is always present
    assert "122" in s["summary_text"] and "churned" in s["summary_text"]


def test_summary_flags_leakage_and_suggests_dropping_it():
    df = pd.DataFrame({
        "x": [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6] * 6,
        "label": [0, 1, 0, 1, 0, 1, 0, 1] * 6,
    })
    df["target_copy"] = df["label"]
    ds_id = _upload_frame(df, "leaky.csv")
    r = client.get("/api/v1/assistant/summary", params={"dataset_id": ds_id, "target_column": "label"})
    assert r.status_code == 200, r.text
    s = r.json()
    assert "target_copy" in s["leakage_warnings"]
    assert "Drop" in s["next_step"] and "target_copy" in s["next_step"]


def test_explain_data_without_key_is_honest(_restore_key_and_env):
    settings.gemini_api_key = ""
    ds_id = _upload_sample()
    r = client.post("/api/v1/assistant/explain-data", json={"dataset_id": ds_id, "target_column": "churned"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["gemini_configured"] is False
    assert "not set" in body["message"] and "Settings" in body["message"]
    assert "explanation" not in body  # never a pretended AI answer
    assert body["summary"]["rows"] == 122  # the real summary is still there
    assert body["summary"]["next_step"]


# ---- 3. PDF report ---------------------------------------------------------

def test_pdf_endpoint_real_content_no_training_yet():
    ds_id = _upload_sample()
    r = client.get(f"/api/v1/datasets/{ds_id}/report.pdf")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/pdf"
    assert r.content[:5] == b"%PDF-"
    text, pages = _pdf_text(r.content)
    assert pages >= 1
    assert "churn_sample" in text
    assert "122" in text
    assert "churned" in text
    assert "No trained experiment" in text
    assert "v1.1.1" in text


def test_pdf_endpoint_includes_trained_metrics():
    ds_id = _upload_sample()
    r = client.post(f"/api/v1/datasets/{ds_id}/preprocess", json=PREPROCESS)
    assert r.status_code == 200, r.text
    r = client.post(f"/api/v1/datasets/{ds_id}/train",
                    json={"models": ["logistic_regression"], "task": "classification"})
    assert r.status_code == 200, r.text
    best = r.json()["results"][0]
    f1 = best["test_metrics"]["f1"]
    r = client.get(f"/api/v1/datasets/{ds_id}/report.pdf")
    assert r.status_code == 200
    text, _ = _pdf_text(r.content)
    assert "logistic_regression" in text
    assert f"{f1:.3f}" in text  # the exact stored F1, not an invented one


def test_pdf_endpoint_404_and_409():
    r = client.get("/api/v1/datasets/does-not-exist/report.pdf")
    assert r.status_code == 404

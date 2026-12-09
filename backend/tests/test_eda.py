import os
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app, raise_server_exceptions=False)
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "samples" / "churn_sample.csv"


def _project_id():
    r = client.post("/api/v1/projects", json={"name": "EDA Test Project"})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def test_upload_and_profile_sample():
    assert SAMPLE.exists(), f"sample missing: {SAMPLE}"
    pid = _project_id()
    with SAMPLE.open("rb") as f:
        r = client.post("/api/v1/datasets/upload", data={"project_id": pid}, files={"file": ("churn_sample.csv", f, "text/csv")})
    assert r.status_code == 201, r.text
    ds = r.json()
    assert ds["rows"] == 122, ds
    assert ds["columns_count"] == 5
    assert ds["status"] == "profiled"

    r = client.get(f"/api/v1/datasets/{ds['id']}/profile")
    assert r.status_code == 200, r.text
    prof = r.json()
    assert prof["shape"] == {"rows": 122, "columns": 5}
    assert prof["duplicate_rows"] == 2
    assert prof["missing"]["age"] == 6
    # Unique counts per column (EDA display: profile table + top-10 rule).
    by_name = {c["name"]: c for c in prof["columns"]}
    assert by_name["plan"]["unique"] == 3
    assert by_name["churned"]["unique"] == 2
    assert by_name["age"]["unique"] == 51
    assert by_name["age"]["missing_pct"] == round(6 / 122 * 100, 2)
    assert "monthly_spend" in prof["numeric_summary"]
    assert "plan" in prof["categorical_distribution"]
    assert "age" in prof["correlation"]

    r = client.get(f"/api/v1/datasets/{ds['id']}/preview?limit=3")
    assert r.status_code == 200
    assert len(r.json()["rows"]) == 3

    r = client.get(f"/api/v1/datasets/{ds['id']}/eda-report")
    assert r.status_code == 200
    assert "EDA Report" in r.text
    assert "duplicate" in r.text.lower()


def test_upload_rejects_bad_type():
    pid = _project_id()
    r = client.post("/api/v1/datasets/upload", data={"project_id": pid}, files={"file": ("evil.exe", b"nope", "application/octet-stream")})
    assert r.status_code == 400

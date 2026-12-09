from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app, raise_server_exceptions=False)
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "samples" / "churn_sample.csv"


def _upload_dataset():
    r = client.post("/api/v1/projects", json={"name": "Assistant Test Project"})
    pid = r.json()["id"]
    with SAMPLE.open("rb") as f:
        r = client.post("/api/v1/datasets/upload", data={"project_id": pid}, files={"file": ("churn_sample.csv", f, "text/csv")})
    assert r.status_code == 201, r.text
    return pid, r.json()["id"]


def test_analyze_dataset_via_agent():
    pid, ds_id = _upload_dataset()
    r = client.post("/api/v1/assistant/chat", json={"message": "analyze my dataset", "dataset_id": ds_id, "project_id": pid})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["intent"] == "analyze"
    assert "122" in data["reply"]  # real row count from the profiler, not invented
    assert data["tool_results"]["analyze"]["profile"]["shape"]["rows"] == 122


def test_train_requires_approval_then_runs():
    pid, ds_id = _upload_dataset()
    # Without approval -> checkpoint
    r = client.post("/api/v1/assistant/chat", json={"message": "train classification models, target churned", "dataset_id": ds_id, "project_id": pid, "approved": False})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["intent"] == "train"
    assert data["needs_approval"] is True
    assert data["status"] == "awaiting_approval"
    # With approval -> real training runs
    r = client.post("/api/v1/assistant/chat", json={"message": "train classification models, target churned", "dataset_id": ds_id, "project_id": pid, "approved": True, "conversation_id": data["conversation_id"]})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["needs_approval"] is False
    assert "best model" in data["reply"]
    assert data["tool_results"]["train"]["best_model"] in ("logistic_regression", "random_forest")
    # Conversation history persisted
    r = client.get(f"/api/v1/assistant/conversations/{data['conversation_id']}")
    assert r.status_code == 200
    assert len(r.json()["messages"]) >= 4


def test_chat_without_dataset():
    r = client.post("/api/v1/assistant/chat", json={"message": "analyze my dataset"})
    assert r.status_code == 200, r.text
    assert "upload" in r.json()["reply"].lower()


def test_deploy_points_to_package_generation():
    pid, ds_id = _upload_dataset()
    r = client.post("/api/v1/assistant/chat", json={"message": "deploy my model with docker", "dataset_id": ds_id, "project_id": pid})
    assert r.status_code == 200, r.text
    assert "Deployment page" in r.json()["reply"]

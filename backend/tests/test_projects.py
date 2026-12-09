from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app, raise_server_exceptions=False)


def test_create_and_list_project():
    r = client.post("/api/v1/projects", json={"name": "Salt Test Project", "description": "phase 3 test"})
    assert r.status_code == 201, r.text
    pid = r.json()["id"]

    r = client.get("/api/v1/projects")
    assert r.status_code == 200
    assert any(p["id"] == pid for p in r.json())

    r = client.get(f"/api/v1/projects/{pid}")
    assert r.status_code == 200
    assert r.json()["name"] == "Salt Test Project"

    # Dataset metadata under that project (file upload itself is Phase 4)
    r = client.post("/api/v1/datasets", json={"project_id": pid, "name": "sample.csv", "file_type": "csv"})
    assert r.status_code == 201, r.text
    assert r.json()["status"] == "registered"

    r = client.get("/api/v1/projects/does-not-exist")
    assert r.status_code == 404

    r = client.delete(f"/api/v1/projects/{pid}")
    assert r.status_code == 204

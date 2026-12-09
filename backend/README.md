# MLForge AI — Backend (Phase 3)

FastAPI + SQLAlchemy + Pydantic. SQLite fallback locally, Postgres in Docker.

## Run
```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
# http://localhost:8000/docs
```

## Endpoints (Phase 3)
- `GET /` — app info
- `GET /health` — status + LLM provider (Gemini, configured or not — never leaks the key)
- `POST /api/v1/projects` / `GET /api/v1/projects` / `GET /api/v1/projects/{id}` / `DELETE /api/v1/projects/{id}`
- `POST /api/v1/datasets` (metadata only) / `GET /api/v1/datasets?project_id=…` / `GET /api/v1/datasets/{id}`

File upload, EDA, training etc. are later phases — not faked here.

## Tests
```bash
pytest -q
```
Uses a temp SQLite DB via TestClient; tables are created on startup.

## DB models
See `app/database/models.py` — users, projects, datasets, experiments, training_runs, model_artifacts, evaluation_metrics, conversations, messages, agent_executions, background_jobs, reports. Migrations: `alembic/` (autogenerate from Phase 3 onwards).

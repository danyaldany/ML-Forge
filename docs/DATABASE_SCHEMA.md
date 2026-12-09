# MLForge AI — Database Schema

SQLite by default (`storage/mlforge.db`); Postgres via `DATABASE_URL`.
Models: `backend/app/database/models.py`. Alembic env skeleton in `backend/alembic/env.py`.

## Tables
- **users** — id, email, name, created_at
- **projects** — id, name, description, created_at
- **datasets** — id, project_id → projects, name, filename, file_type, rows,
  columns_count, file_path, status, `profile_json` (profiler output), created_at
- **preprocessing_configs** — id, dataset_id → datasets, config_json,
  summary_json, train_path, test_path, pipeline_path, created_at
- **experiments** — id, project_id → projects, name, task, target_column,
  status, created_at
- **training_runs** — id, experiment_id → experiments, model_name, status,
  metrics_json, created_at
- **model_artifacts** — id, experiment_id → experiments, name, version
  (`v1`, `v2`, … per model name), file_path, status
  (stage: registered|staging|production|archived), created_at
- **evaluation_metrics** — id, training_run_id → training_runs, metric_name,
  metric_value, created_at
- **conversations** — id, project_id → projects, title, created_at
- **messages** — id, conversation_id → conversations, role (user|assistant),
  content, created_at
- **agent_executions** — id, conversation_id → conversations, agent_name,
  status, log, created_at
- **background_jobs** — id, job_type, status, payload_json, result_json, created_at
- **reports** — id, project_id → projects, title, content, created_at

## File storage (not in the DB, paths are)
- `storage/datasets/<dataset_id>/` — uploaded files
- `storage/preprocessed/<dataset_id>/` — `train.csv`, `test.csv`, `pipeline.joblib`
- `storage/models/<experiment_id>/` — `<model>.joblib`
- `storage/mlruns/` — MLflow local tracking store
- `storage/deployments/<artifact_id>/` — generated package files + `.zip`

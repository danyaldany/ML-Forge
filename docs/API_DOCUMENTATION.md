# MLForge AI — API Documentation

Base URL: `http://localhost:8000` (default). Interactive docs: `/docs`.
All responses are JSON unless noted. Errors use FastAPI's `{"detail": ...}` shape.

## Health & root
- `GET /health` → `{status, app, env, llm_provider, llm_configured, gemini_model}` (never the key)
- `GET /` → `{app, version, phase, docs}`

## Projects — `/api/v1/projects`
- `POST /` `{name, description?}` → 201 Project
- `GET /` → list
- `GET /{project_id}` → one project
- `DELETE /{project_id}` → 204

## Datasets — `/api/v1/datasets`
- `POST /upload` (multipart: `project_id`, `file`) → 201 Dataset (CSV/Excel/JSON, ≤100 MB)
- `GET /` → list
- `GET /{id}` → one dataset
- `GET /{id}/profile` → shape, dtypes, missing, duplicates, numeric summary, outliers, categorical top-10, correlation, quality checks
- `GET /{id}/preview` → first rows
- `GET /{id}/eda-report` → Markdown report (text)

## Preprocessing — `/api/v1/datasets/{id}/preprocess`
- `POST /` — config: `target_column`, `task` (classification|regression),
  `test_size`, `random_state`, `stratify`, `drop_duplicates`,
  `outlier_handling` (none|clip|drop), `numeric_impute` (mean|median|most_frequent),
  `numeric_scaling` (standard|minmax|none), `categorical_encoding` (onehot|ordinal),
  `feature_selection` (none|kbest). **Split first, fit on train only.**
- `GET /{id}/preprocess/latest` → latest config + summary

## Training — `/api/v1/datasets`
- `GET /training/models?task=classification` → available models (XGBoost listed as unavailable when not installed)
- `POST /{id}/train` — `{task, models?, cv_folds, search (none|random), random_state, max_models}`.
  Guards: 409 if not preprocessed, 400 if task mismatch. Returns per-model
  CV mean ± std, test metrics, `best_model` + `selection_note`.

## Evaluation & explainability — `/api/v1/experiments`
- `GET /` → experiments with their models
- `GET /{id}/evaluation?metric=f1|r2` → per-model metrics, confusion matrix,
  classification report, overfitting note, best model **by the chosen metric**
- `GET /{id}/explain?model=...` → permutation + native importance, SHAP if installed
- `GET /{id}/explain/prediction?model=...&row_index=N` → individual prediction + contributions

## Assistant — `/api/v1/assistant`
- `POST /chat` — `{message, dataset_id?, project_id?, target_column?, task?, approved?, conversation_id?}`.
  Training without `approved=true` stops at `awaiting_approval`.
- `GET /conversations/{id}` → message history

## Registry — `/api/v1/registry`
- `GET /models` → registered model versions (metrics, dataset, experiment, stage)
- `GET /models/{id}` → detail + version history
- `POST /models/{id}/stage` — `{stage: registered|staging|production|archived}`
- `GET /models/{id}/download` → `.joblib` file
- `GET /mlflow-status` → MLflow availability + tracking URI

## Deployment — `/api/v1/deployment`
- `POST /package/{artifact_id}` → generates the prediction-API zip
- `GET /package/{artifact_id}/download` → the zip (404 until generated)

## Generated prediction API (inside the zip)
- `GET /health` → `{status, model, version, task, target}`
- `POST /predict` — `{"features": {raw feature values}}` → `{"prediction": ..., "probabilities": [...]}` (classification only). Missing features → 400.

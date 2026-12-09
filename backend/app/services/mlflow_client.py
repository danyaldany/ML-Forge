"""Phase 9 — MLflow tracking (local file store under storage/mlruns).
Every training run is logged with params (model, task, cv_folds, search),
metrics (test metrics + CV mean/std) and the model artifact. MLflow logging
is best-effort: if it fails, training still succeeds and the failure is
reported in the response — the DB (Experiment/TrainingRun) is the source of
truth and always works.
"""
from __future__ import annotations

from pathlib import Path

from app.core.config import settings

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except Exception as e:
    mlflow = None  # type: ignore
    MLFLOW_AVAILABLE = False
    MLFLOW_ERROR = str(e)


def mlflow_status() -> dict:
    if MLFLOW_AVAILABLE:
        return {"available": True, "tracking_uri": f"file://{Path(settings.storage_path) / 'mlruns'}"}
    return {"available": False, "reason": f"MLflow is not installed: {MLFLOW_ERROR}"}


def log_run(experiment_name: str, model_name: str, task: str, params: dict,
            metrics: dict, cv_metrics: dict, artifact_path: str) -> dict:
    if not MLFLOW_AVAILABLE:
        return {"logged": False, "reason": "MLflow is not installed."}
    try:
        mlflow.set_tracking_uri(f"file://{Path(settings.storage_path) / 'mlruns'}")
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=model_name):
            mlflow.log_params({"model": model_name, "task": task, **{k: str(v) for k, v in params.items()}})
            flat = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
            if flat:
                mlflow.log_metrics(flat)
            cv_flat = {f"cv_{k}": float(v) for k, v in cv_metrics.items() if isinstance(v, (int, float))}
            if cv_flat:
                mlflow.log_metrics(cv_flat)
            if Path(artifact_path).exists():
                mlflow.log_artifact(artifact_path)
        return {"logged": True, "experiment": experiment_name, "run": model_name}
    except Exception as e:
        return {"logged": False, "reason": f"MLflow logging failed: {e}"}

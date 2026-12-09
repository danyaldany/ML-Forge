"""Phase 7 — Evaluation & Explainability endpoints.
GET /api/v1/experiments — list experiments with their training runs.
GET /api/v1/experiments/{id}/evaluation?metric=f1|r2 — per-model evaluation
  (confusion matrix / report / overfitting) + best-model recommendation by
  the USER-selected metric. Never claims a universally best model.
GET /api/v1/experiments/{id}/explain?model=... — feature importance
  (permutation + native + SHAP if installed, else clear reason).
GET /api/v1/experiments/{id}/explain/prediction?model=...&row_index=N —
  individual test-row prediction explanation.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.base import get_db
from app.database.models import Dataset, EvaluationMetric, Experiment, PreprocessingConfig, TrainingRun
from app.ml_engine.evaluation.evaluate import evaluate_model
from app.ml_engine.explainability.explain import explain_model, explain_prediction
from app.ml_engine.training.label_mapping import load_model_file
from app.services.cleanup import delete_experiment_record

router = APIRouter(prefix="/experiments", tags=["evaluation"])


def _load_experiment_data(db: Session, experiment_id: str):
    exp = db.get(Experiment, experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
    runs = db.query(TrainingRun).filter(TrainingRun.experiment_id == experiment_id).all()
    if not runs:
        raise HTTPException(status_code=404, detail="Experiment has no training runs yet.")
    # Resolve the dataset this experiment TRAINED on (recorded at train
    # time). The old "newest dataset in the project" lookup broke the
    # moment a one-click fix created a newer, un-preprocessed copy (409).
    # Old experiments (dataset_id NULL) keep the old behaviour.
    if getattr(exp, "dataset_id", None):
        dataset = db.get(Dataset, exp.dataset_id)
    else:
        dataset = db.query(Dataset).filter(Dataset.project_id == exp.project_id).order_by(Dataset.created_at.desc()).first()
    prep = None
    if dataset:
        prep = db.query(PreprocessingConfig).filter(PreprocessingConfig.dataset_id == dataset.id).order_by(PreprocessingConfig.created_at.desc()).first()
    if not prep:
        raise HTTPException(status_code=409, detail="Preprocessed splits not found for this experiment.")
    train_df = pd.read_csv(prep.train_path)
    test_df = pd.read_csv(prep.test_path)
    target = json.loads(prep.config_json)["target_column"]
    return exp, runs, train_df, test_df, target


def _load_model(experiment_id: str, model_name: str):
    path = Path(settings.storage_path) / "models" / experiment_id / f"{model_name}.joblib"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Model artifact not found: {model_name}")
    # Dict artifacts (XGBoost trained on encoded labels) load as a
    # LabelMappedModel whose predictions are in the original labels.
    return load_model_file(path)


@router.get("", tags=["experiments"])
def list_experiments(db: Session = Depends(get_db)):
    exps = db.query(Experiment).order_by(Experiment.created_at.desc()).all()
    out = []
    for e in exps:
        runs = db.query(TrainingRun).filter(TrainingRun.experiment_id == e.id).all()
        # History compare (18 Nov 2026 model-charts feature): each run's real
        # stored test metrics, so past experiments can be compared side by side
        # without re-running evaluation.
        run_list = []
        for r in runs:
            try:
                metrics = json.loads(r.metrics_json) if r.metrics_json else {}
            except Exception:
                metrics = {}
            run_list.append({"model_name": r.model_name, "metrics": metrics})
        out.append({"id": e.id, "name": e.name, "task": e.task, "target_column": e.target_column,
                    "status": e.status, "created_at": e.created_at, "models": [r.model_name for r in runs],
                    "runs": run_list})
    return out


@router.delete("/{experiment_id}", status_code=204)
def delete_experiment(experiment_id: str, db: Session = Depends(get_db)):
    """Delete an experiment, its training runs, metrics, registered artifacts and model files."""
    exp = db.get(Experiment, experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
    delete_experiment_record(db, exp)
    db.commit()
    return None


@router.get("/{experiment_id}/evaluation")
def get_evaluation(experiment_id: str, metric: str = "f1", db: Session = Depends(get_db)):
    exp, runs, train_df, test_df, target = _load_experiment_data(db, experiment_id)
    X_train, y_train = train_df.drop(columns=[target]).to_numpy(), train_df[target].to_numpy()
    X_test, y_test = test_df.drop(columns=[target]).to_numpy(), test_df[target].to_numpy()
    evaluations = []
    for run in runs:
        model = _load_model(experiment_id, run.model_name)
        ev = evaluate_model(model, X_train, y_train, X_test, y_test, exp.task)
        evaluations.append({"model": run.model_name, **ev})
        # Persist test metrics
        for k, v in ev["test_metrics"].items():
            if v is not None:
                db.add(EvaluationMetric(training_run_id=run.id, metric_name=k, metric_value=float(v)))
    db.commit()
    primary = metric if metric in evaluations[0]["test_metrics"] else ("f1" if exp.task == "classification" else "r2")
    best = max(evaluations, key=lambda e: e["test_metrics"][primary] if e["test_metrics"].get(primary) is not None else -1e9)
    return {
        "experiment_id": experiment_id, "task": exp.task, "target_column": target,
        "metric_used": primary, "best_model": best["model"],
        "recommendation": f"Best by test {primary}: {best['model']} — ye sirf is metric se best hai, universally best nahi. Doosri metrics bhi dekho.",
        "evaluations": evaluations,
    }


@router.get("/{experiment_id}/explain")
def get_explain(experiment_id: str, model: str, db: Session = Depends(get_db)):
    exp, runs, train_df, test_df, target = _load_experiment_data(db, experiment_id)
    if model not in [r.model_name for r in runs]:
        raise HTTPException(status_code=404, detail=f"Model not in this experiment: {model}")
    m = _load_model(experiment_id, model)
    feature_names = [c for c in train_df.columns if c != target]
    X_train, y_train = train_df.drop(columns=[target]).to_numpy(), train_df[target].to_numpy()
    X_test, y_test = test_df.drop(columns=[target]).to_numpy(), test_df[target].to_numpy()
    return {"experiment_id": experiment_id, "model": model, "task": exp.task,
            **explain_model(m, X_train, y_train, X_test, y_test, feature_names, exp.task)}


@router.get("/{experiment_id}/explain/prediction")
def get_prediction_explanation(experiment_id: str, model: str, row_index: int = 0, db: Session = Depends(get_db)):
    exp, runs, train_df, test_df, target = _load_experiment_data(db, experiment_id)
    if model not in [r.model_name for r in runs]:
        raise HTTPException(status_code=404, detail=f"Model not in this experiment: {model}")
    if row_index < 0 or row_index >= len(test_df):
        raise HTTPException(status_code=400, detail=f"row_index out of range 0..{len(test_df)-1}")
    m = _load_model(experiment_id, model)
    feature_names = [c for c in test_df.columns if c != target]
    X_train, y_train = train_df.drop(columns=[target]).to_numpy(), train_df[target].to_numpy()
    X_test = test_df.drop(columns=[target]).to_numpy()
    y_test = test_df[target].to_numpy()
    row = X_test[row_index]
    out = explain_prediction(m, row, feature_names, exp.task, X_test=X_test, y_test=y_test, X_train=X_train, y_train=y_train)
    actual = y_test[row_index]
    try:
        actual = int(actual) if exp.task == "classification" else float(actual)
    except (TypeError, ValueError):
        pass  # string class label ('No'/'Yes') — keep as-is
    out["actual"] = actual
    out["row_index"] = row_index
    return out

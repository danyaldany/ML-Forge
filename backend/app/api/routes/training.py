"""Phase 6 — AutoML Training endpoints.
POST /api/v1/datasets/{id}/train — trains ONLY the requested models on the
latest PREPROCESSED splits (Phase 5). No training on raw data, no leakage:
the preprocessor was already fitted on train only.
Each fitted model is saved under storage/models/<experiment_id>/<model>.joblib
and a TrainingRun row is created per model.
"""
import json
import uuid
from pathlib import Path

import joblib
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.base import get_db
from app.database.models import Dataset, Experiment, ModelArtifact, PreprocessingConfig, TrainingRun
from app.ml_engine.training.trainer import available_models, train_models
from app.schemas.training import TrainOut, TrainRequest
from app.services.mlflow_client import log_run as mlflow_log_run

router = APIRouter(prefix="/datasets", tags=["training"])

DEFAULTS = {
    "classification": ["logistic_regression", "random_forest"],
    "regression": ["linear_regression", "random_forest_regressor"],
}


@router.get("/training/models")
def list_models(task: str = "classification"):
    if task not in ("classification", "regression"):
        raise HTTPException(status_code=400, detail="task must be classification or regression")
    return {"task": task, "models": available_models(task)}


@router.post("/{dataset_id}/train", response_model=TrainOut)
def train_dataset(dataset_id: str, payload: TrainRequest, db: Session = Depends(get_db)):
    d = db.get(Dataset, dataset_id)
    if not d:
        raise HTTPException(status_code=404, detail="Dataset not found")
    prep = db.query(PreprocessingConfig).filter(PreprocessingConfig.dataset_id == dataset_id).order_by(PreprocessingConfig.created_at.desc()).first()
    if not prep:
        raise HTTPException(status_code=409, detail="Dataset has not been preprocessed yet — run Phase 5 preprocessing first.")
    prep_config = json.loads(prep.config_json)
    if prep_config.get("task") != payload.task:
        raise HTTPException(status_code=400, detail=f"Preprocessing was run for task '{prep_config.get('task')}', but training requested '{payload.task}'. Re-run preprocessing with the matching task.")
    target = prep_config["target_column"]
    try:
        train_df = pd.read_csv(prep.train_path)
        test_df = pd.read_csv(prep.test_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not read preprocessed splits: {e}")
    X_train = train_df.drop(columns=[target]).to_numpy()
    y_train = train_df[target].to_numpy()
    X_test = test_df.drop(columns=[target]).to_numpy()
    y_test = test_df[target].to_numpy()

    models = payload.models or DEFAULTS[payload.task]
    try:
        outcome = train_models(X_train, y_train, X_test, y_test, payload.task, models,
                               cv_folds=payload.cv_folds, search=payload.search,
                               random_state=payload.random_state, max_models=payload.max_models)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    experiment = Experiment(project_id=d.project_id, dataset_id=d.id, name=f"Train {d.name} ({payload.task})",
                            task=payload.task, target_column=target, status="completed")
    db.add(experiment)
    db.commit()
    db.refresh(experiment)
    model_dir = Path(settings.storage_path) / "models" / experiment.id
    model_dir.mkdir(parents=True, exist_ok=True)
    for res in outcome["results"]:
        artifact_path = model_dir / f"{res['model']}.joblib"
        # XGBoost trained on integer-encoded labels: save the model together
        # with the original label classes (plain dict — unpickles anywhere,
        # including the standalone deployment package) so predictions map
        # back to the original labels. All other models save bare.
        to_save = outcome["fitted"][res["model"]]
        if res.get("label_classes"):
            to_save = {"model": to_save, "label_classes": res["label_classes"]}
        joblib.dump(to_save, artifact_path)
        db.add(TrainingRun(experiment_id=experiment.id, model_name=res["model"],
                           status="completed", metrics_json=json.dumps(res["test_metrics"])))
        # Phase 9 — register in the model registry (version per model name)
        prior = db.query(ModelArtifact).filter(ModelArtifact.name == res["model"]).count()
        db.add(ModelArtifact(experiment_id=experiment.id, name=res["model"],
                             version=f"v{prior + 1}", file_path=str(artifact_path), status="registered"))
        # Phase 9 — MLflow tracking (best-effort, never breaks training)
        mlflow_log_run(experiment.name, res["model"], payload.task,
                       {"cv_folds": payload.cv_folds, "search": payload.search, "random_state": payload.random_state},
                       res["test_metrics"], res.get("cv", {}), str(artifact_path))
    db.commit()
    return TrainOut(experiment_id=experiment.id, dataset_id=dataset_id, task=payload.task,
                    results=outcome["results"], skipped=outcome["skipped"],
                    best_model=outcome["best_model"], best_metric=outcome["best_metric"],
                    best_value=outcome["best_value"], selection_note=outcome["selection_note"])

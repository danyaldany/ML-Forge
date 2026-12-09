"""Phase 9 — Model Registry endpoints.
GET /api/v1/registry/models — every registered model version with metrics,
  dataset reference, experiment, stage and created date.
GET /api/v1/registry/models/{artifact_id} — detail + history of that model name.
POST /api/v1/registry/models/{artifact_id}/stage — move a version between
  stages: registered → staging → production → archived.
GET /api/v1/registry/models/{artifact_id}/download — the .joblib artifact.
POST /api/v1/registry/models/{artifact_id}/predict-batch — upload a CSV of
  new rows, download a CSV with predictions (+ probability_* columns for
  classification). Input has no target column — that is normal. Row cap:
  10,000 (see app.services.predict.BATCH_MAX_ROWS).
GET /api/v1/registry/mlflow-status — is MLflow tracking available, and where.
"""
import io
import json
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database.base import get_db
from app.database.models import Dataset, Experiment, ModelArtifact, TrainingRun
from app.services.cleanup import delete_model_artifact_record
from app.services.mlflow_client import mlflow_status
from app.services.predict import BATCH_MAX_ROWS, load_prediction_context, predict_frame

router = APIRouter(prefix="/registry", tags=["registry"])

STAGES = ("registered", "staging", "production", "archived")


class StageRequest(BaseModel):
    stage: str = Field(pattern="^(registered|staging|production|archived)$")


def _artifact_view(db: Session, a: ModelArtifact) -> dict:
    exp = db.get(Experiment, a.experiment_id)
    run = db.query(TrainingRun).filter(
        TrainingRun.experiment_id == a.experiment_id, TrainingRun.model_name == a.name).first()
    dataset_name = None
    if exp:
        if getattr(exp, "dataset_id", None):
            ds = db.get(Dataset, exp.dataset_id)
        else:
            ds = db.query(Dataset).filter(Dataset.project_id == exp.project_id).order_by(Dataset.created_at.desc()).first()
        dataset_name = ds.name if ds else None
    return {"id": a.id, "name": a.name, "version": a.version, "stage": a.status,
            "experiment_id": a.experiment_id, "experiment_name": exp.name if exp else None,
            "task": exp.task if exp else None, "target_column": exp.target_column if exp else None,
            "dataset": dataset_name, "metrics": json.loads(run.metrics_json) if run else {},
            "file_path": a.file_path, "created_at": a.created_at}


@router.get("/models")
def list_models(db: Session = Depends(get_db)):
    arts = db.query(ModelArtifact).order_by(ModelArtifact.created_at.desc()).all()
    return [_artifact_view(db, a) for a in arts]


@router.get("/models/{artifact_id}")
def get_model(artifact_id: str, db: Session = Depends(get_db)):
    a = db.get(ModelArtifact, artifact_id)
    if not a:
        raise HTTPException(status_code=404, detail="Model artifact not found")
    history = db.query(ModelArtifact).filter(ModelArtifact.name == a.name).order_by(ModelArtifact.created_at).all()
    return {**_artifact_view(db, a),
            "history": [{"version": h.version, "stage": h.status, "created_at": h.created_at, "id": h.id} for h in history]}


@router.delete("/models/{artifact_id}", status_code=204)
def delete_model(artifact_id: str, db: Session = Depends(get_db)):
    """Delete a registered model version and its stored .joblib file. The experiment stays."""
    a = db.get(ModelArtifact, artifact_id)
    if not a:
        raise HTTPException(status_code=404, detail="Model artifact not found")
    delete_model_artifact_record(db, a)
    db.commit()
    return None


@router.post("/models/{artifact_id}/stage")
def set_stage(artifact_id: str, payload: StageRequest, db: Session = Depends(get_db)):
    a = db.get(ModelArtifact, artifact_id)
    if not a:
        raise HTTPException(status_code=404, detail="Model artifact not found")
    a.status = payload.stage
    db.commit()
    return _artifact_view(db, a)


@router.get("/models/{artifact_id}/download")
def download_model(artifact_id: str, db: Session = Depends(get_db)):
    a = db.get(ModelArtifact, artifact_id)
    if not a:
        raise HTTPException(status_code=404, detail="Model artifact not found")
    path = Path(a.file_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Artifact file is missing from storage")
    return FileResponse(path, filename=f"{a.name}-{a.version}.joblib", media_type="application/octet-stream")


@router.post("/models/{artifact_id}/predict-batch")
async def predict_batch(artifact_id: str, file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Batch prediction (smart features, Nov 2026): upload a CSV of new
    rows, get back a CSV with the same columns plus `prediction` (and
    `probability_<class>` columns for classification). The input CSV has
    no target column — that is normal, do not require it. Extra columns
    are ignored; missing text becomes ""; bad numerics become NaN for the
    fitted imputer — the exact predict_row rules. Row cap: 10,000."""
    try:
        ctx = load_prediction_context(db, artifact_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not parse the uploaded file as CSV.")
    if len(df) == 0:
        raise HTTPException(status_code=400, detail="The CSV has no rows.")
    if len(df) > BATCH_MAX_ROWS:
        raise HTTPException(status_code=400, detail=f"Row limit is {BATCH_MAX_ROWS:,} — this file has {len(df):,} rows. Split it and retry.")
    try:
        out = predict_frame(ctx, df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")
    csv_bytes = out.to_csv(index=False).encode("utf-8")
    return Response(content=csv_bytes, media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="predictions-{artifact_id[:8]}.csv"'})


@router.get("/mlflow-status")
def mlflow_status_endpoint():
    return mlflow_status()

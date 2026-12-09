"""Phase 5 — Preprocessing endpoints.
POST /api/v1/datasets/{id}/preprocess — user reviews config first (the request IS
the config), then execution runs leakage-free: split first, fit on train only.
Processed splits + fitted pipeline are saved under storage/preprocessed/<dataset_id>/.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.base import get_db
from app.database.models import Dataset, PreprocessingConfig
from app.ml_engine.data_analysis.profiler import load_dataframe
from app.ml_engine.preprocessing.pipeline import matrix_to_dataframe, preprocess_dataframe
from app.schemas.preprocessing import PreprocessOut, PreprocessRequest

router = APIRouter(prefix="/datasets", tags=["preprocessing"])


@router.post("/{dataset_id}/preprocess", response_model=PreprocessOut)
def run_preprocess(dataset_id: str, payload: PreprocessRequest, db: Session = Depends(get_db)):
    d = db.get(Dataset, dataset_id)
    if not d:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if not d.file_path or d.status != "profiled":
        raise HTTPException(status_code=409, detail="Dataset has no file/profile yet — upload first.")
    try:
        df = load_dataframe(d.file_path)
        result = preprocess_dataframe(df, payload.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    out_dir = Path(settings.storage_path) / "preprocessed" / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    # Save splits as CSV (features + target) and the fitted pipeline.
    # matrix_to_dataframe handles the sparse output a TF-IDF branch
    # produces (pd.DataFrame(sparse) would misread it as a single column).
    train_df = matrix_to_dataframe(result["X_train"], result["feature_names"])
    train_df[payload.target_column] = result["y_train"]
    test_df = matrix_to_dataframe(result["X_test"], result["feature_names"])
    test_df[payload.target_column] = result["y_test"]
    train_path = out_dir / "train.csv"
    test_path = out_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    pipeline_path = out_dir / "pipeline.joblib"
    joblib.dump({"preprocessor": result["preprocessor"], "selector": result["selector"],
                 "feature_names": result["feature_names"], "target": payload.target_column}, pipeline_path)

    rec = PreprocessingConfig(
        dataset_id=dataset_id,
        config_json=json.dumps(payload.model_dump()),
        summary_json=json.dumps(result["summary"]),
        train_path=str(train_path),
        test_path=str(test_path),
        pipeline_path=str(pipeline_path),
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return PreprocessOut(config_id=rec.id, dataset_id=dataset_id, summary=result["summary"])


@router.get("/{dataset_id}/preprocess/latest")
def latest_preprocess(dataset_id: str, db: Session = Depends(get_db)):
    d = db.get(Dataset, dataset_id)
    if not d:
        raise HTTPException(status_code=404, detail="Dataset not found")
    rec = db.query(PreprocessingConfig).filter(PreprocessingConfig.dataset_id == dataset_id).order_by(PreprocessingConfig.created_at.desc()).first()
    if not rec:
        raise HTTPException(status_code=404, detail="No preprocessing run yet for this dataset.")
    return {"config_id": rec.id, "dataset_id": dataset_id, "config": json.loads(rec.config_json), "summary": json.loads(rec.summary_json)}

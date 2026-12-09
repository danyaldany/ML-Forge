"""Batch + single-row prediction against a registered model artifact
(smart features, Nov 2026).

This is the shared prediction context used by the batch-predict endpoint.
It resolves everything the deployment package resolves (dataset -> latest
preprocessing config -> fitted pipeline, feature list, task, target) and
applies the EXACT predict_row rules from the generated package:
  - extra columns are ignored (including dropped high-cardinality ones)
  - a target column in the input is ignored (batch input normally has none)
  - missing text becomes "" (an empty document for TF-IDF)
  - missing/invalid numerics become NaN for the fitted imputer
  - dict artifacts (XGBoost trained on encoded labels) load as a
    LabelMappedModel, so predictions come back in the original labels

Row cap: BATCH_MAX_ROWS (10,000) — a CSV larger than that is rejected
with a clear error instead of being silently truncated.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.database.models import Dataset, Experiment, ModelArtifact, PreprocessingConfig
from app.ml_engine.training.label_mapping import load_model_file

BATCH_MAX_ROWS = 10_000


def load_prediction_context(db: Session, artifact_id: str) -> dict:
    """Resolve model + fitted pipeline + features for a registered artifact.

    Raises ValueError with a clear message when anything is missing
    (artifact, experiment, dataset, or fitted pipeline)."""
    art = db.get(ModelArtifact, artifact_id)
    if not art:
        raise ValueError("Model artifact not found")
    model_path = Path(art.file_path)
    if not model_path.exists():
        raise ValueError("Model artifact file is missing from storage")
    model = load_model_file(model_path)
    exp = db.get(Experiment, art.experiment_id)
    if not exp:
        raise ValueError("Experiment not found for this artifact")
    # The dataset this experiment TRAINED on (recorded at train time), not
    # the newest in the project — a one-click fix creates a newer,
    # un-preprocessed copy that must not shadow the trained one.
    if getattr(exp, "dataset_id", None):
        ds = db.get(Dataset, exp.dataset_id)
    else:
        ds = db.query(Dataset).filter(Dataset.project_id == exp.project_id).order_by(Dataset.created_at.desc()).first()
    if not ds:
        raise ValueError("Dataset not found for this experiment")
    prep = db.query(PreprocessingConfig).filter(PreprocessingConfig.dataset_id == ds.id).order_by(PreprocessingConfig.created_at.desc()).first()
    if not prep or not Path(prep.pipeline_path).exists():
        raise ValueError("Fitted preprocessing pipeline not found — cannot predict without it")
    profile = json.loads(ds.profile_json or "{}")
    all_cols = [c["name"] for c in profile.get("columns", [])] or [c for c in json.loads(prep.config_json).get("columns", [])]
    features = [c for c in all_cols if c != exp.target_column]
    try:
        prep_summary = json.loads(prep.summary_json or "{}")
    except (ValueError, TypeError):
        prep_summary = {}
    dropped_hc = prep_summary.get("dropped_high_cardinality_columns") or []
    dropped_names = {e["column"] if isinstance(e, dict) else str(e) for e in dropped_hc}
    if dropped_names:
        features = [c for c in features if c not in dropped_names]
    pipeline = joblib.load(prep.pipeline_path)
    return {
        "artifact": art,
        "model": model,
        "experiment": exp,
        "dataset": ds,
        "features": features,
        "target": exp.target_column,
        "task": exp.task,
        "preprocessor": pipeline["preprocessor"],
        "selector": pipeline.get("selector"),
        "dropped_columns": sorted(dropped_names),
    }


def _numeric_features(preprocessor) -> set[str]:
    """Feature names the fitted preprocessor treats as numeric (the 'num'
    branch of the ColumnTransformer) — the same signal the generated
    Streamlit app's widget_spec() uses."""
    numeric = set()
    for name, _trans, cols in getattr(preprocessor, "transformers_", []):
        if name == "num":
            numeric.update(str(c) for c in cols)
    return numeric


def predict_frame(ctx: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Predict for a frame of raw rows. Returns the input frame plus a
    `prediction` column (and `probability_<class>` columns for
    classification). The input frame is never mutated."""
    features = ctx["features"]
    preprocessor = ctx["preprocessor"]
    selector = ctx["selector"]
    model = ctx["model"]
    task = ctx["task"]
    numeric = _numeric_features(preprocessor)

    # Build the feature frame in FEATURES order: extra columns (including a
    # target column and dropped high-cardinality ones) are ignored; a
    # missing feature becomes NaN (numeric) or "" (text) below.
    frame = pd.DataFrame({f: df[f] if f in df.columns else np.nan for f in features})
    for f in features:
        if f in numeric:
            frame[f] = pd.to_numeric(frame[f], errors="coerce")
    for c in frame.select_dtypes(include=["object"]).columns:
        frame[c] = frame[c].fillna("")
    X = preprocessor.transform(frame)
    if selector is not None:
        X = selector.transform(X)
    preds = model.predict(X)
    out = df.copy()
    if task == "classification":
        out["prediction"] = [p.item() if hasattr(p, "item") else p for p in preds]
    else:
        out["prediction"] = [float(p) for p in preds]
    if task == "classification" and hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)
            classes = getattr(model, "classes_", range(proba.shape[1]))
            for i, c in enumerate(classes):
                out[f"probability_{c}"] = [float(p) for p in proba[:, i]]
        except Exception:
            pass
    return out

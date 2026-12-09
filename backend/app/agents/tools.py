"""Phase 8 — Agent tools. Every tool calls the REAL backend engines
(Phase 4 profiler, Phase 5 preprocessor, Phase 6 trainer, Phase 7
evaluation/explainability). No tool ever invents a result.
Each tool returns (result_dict, log_line).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sqlalchemy.orm import Session

from app.database.models import Dataset, Experiment, ModelArtifact, PreprocessingConfig, TrainingRun
from app.ml_engine.data_analysis.profiler import profile_file
from app.ml_engine.evaluation.evaluate import evaluate_model
from app.ml_engine.explainability.explain import explain_model
from app.ml_engine.preprocessing.pipeline import matrix_to_dataframe, preprocess_dataframe
from app.ml_engine.training.label_mapping import load_model_file
from app.ml_engine.training.trainer import train_models

DEFAULT_PREPROCESS = {
    "test_size": 0.2, "random_state": 42, "stratify": True, "drop_duplicates": True,
    "outlier_handling": "none", "numeric_impute": "median", "numeric_scaling": "standard",
    "categorical_encoding": "onehot", "feature_selection": "none", "kbest_k": 0,
}


def analyze_dataset(db: Session, dataset_id: str) -> tuple[dict, str]:
    d = db.get(Dataset, dataset_id)
    if not d or not d.file_path:
        return {"error": "Dataset not found or has no file yet. Upload a CSV first."}, "dataset_agent: no file"
    profile = profile_file(d.file_path)
    return {"dataset": d.name, "profile": profile}, f"dataset_agent: profiled {d.name} ({profile['shape']['rows']} rows)"


def preprocess_dataset(db: Session, dataset_id: str, target: str, task: str = "classification") -> tuple[dict, str]:
    from app.ml_engine.data_analysis.profiler import load_dataframe
    from app.core.config import settings
    d = db.get(Dataset, dataset_id)
    if not d or not d.file_path:
        return {"error": "Dataset not found or has no file yet."}, "preprocess_agent: no file"
    cfg = {**DEFAULT_PREPROCESS, "target_column": target, "task": task}
    result = preprocess_dataframe(load_dataframe(d.file_path), cfg)
    out_dir = Path(settings.storage_path) / "preprocessed" / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df = matrix_to_dataframe(result["X_train"], result["feature_names"]); train_df[target] = result["y_train"]
    test_df = matrix_to_dataframe(result["X_test"], result["feature_names"]); test_df[target] = result["y_test"]
    train_df.to_csv(out_dir / "train.csv", index=False); test_df.to_csv(out_dir / "test.csv", index=False)
    joblib.dump({"preprocessor": result["preprocessor"], "selector": result["selector"],
                 "feature_names": result["feature_names"], "target": target}, out_dir / "pipeline.joblib")
    rec = PreprocessingConfig(dataset_id=dataset_id, config_json=json.dumps(cfg),
                              summary_json=json.dumps(result["summary"]),
                              train_path=str(out_dir / "train.csv"), test_path=str(out_dir / "test.csv"),
                              pipeline_path=str(out_dir / "pipeline.joblib"))
    db.add(rec); db.commit()
    return {"summary": result["summary"]}, f"preprocess_agent: train {result['summary']['train_rows']} / test {result['summary']['test_rows']}"


def train_dataset(db: Session, dataset_id: str, task: str = "classification", models: list[str] | None = None) -> tuple[dict, str]:
    from app.core.config import settings
    d = db.get(Dataset, dataset_id)
    if not d:
        return {"error": "Dataset not found."}, "train_agent: no dataset"
    prep = db.query(PreprocessingConfig).filter(PreprocessingConfig.dataset_id == dataset_id).order_by(PreprocessingConfig.created_at.desc()).first()
    if not prep:
        return {"error": "Not preprocessed yet."}, "train_agent: no preprocess config"
    cfg = json.loads(prep.config_json)
    target = cfg["target_column"]
    train_df = pd.read_csv(prep.train_path); test_df = pd.read_csv(prep.test_path)
    X_train, y_train = train_df.drop(columns=[target]).to_numpy(), train_df[target].to_numpy()
    X_test, y_test = test_df.drop(columns=[target]).to_numpy(), test_df[target].to_numpy()
    chosen = models or (["logistic_regression", "random_forest"] if task == "classification" else ["linear_regression", "random_forest_regressor"])
    outcome = train_models(X_train, y_train, X_test, y_test, task, chosen, cv_folds=3, search="none", random_state=42)
    exp = Experiment(project_id=d.project_id, dataset_id=d.id, name=f"Agent train {d.name} ({task})", task=task, target_column=target, status="completed")
    db.add(exp); db.commit(); db.refresh(exp)
    model_dir = Path(settings.storage_path) / "models" / exp.id
    model_dir.mkdir(parents=True, exist_ok=True)
    from app.services.mlflow_client import log_run as mlflow_log_run
    for res in outcome["results"]:
        artifact_path = model_dir / f"{res['model']}.joblib"
        to_save = outcome["fitted"][res["model"]]
        if res.get("label_classes"):
            to_save = {"model": to_save, "label_classes": res["label_classes"]}
        joblib.dump(to_save, artifact_path)
        db.add(TrainingRun(experiment_id=exp.id, model_name=res["model"], status="completed", metrics_json=json.dumps(res["test_metrics"])))
        prior = db.query(ModelArtifact).filter(ModelArtifact.name == res["model"]).count()
        db.add(ModelArtifact(experiment_id=exp.id, name=res["model"], version=f"v{prior + 1}",
                             file_path=str(artifact_path), status="registered"))
        mlflow_log_run(exp.name, res["model"], task,
                       {"cv_folds": 3, "search": "none", "random_state": 42},
                       res["test_metrics"], res.get("cv", {}), str(artifact_path))
    db.commit()
    return {"experiment_id": exp.id, "best_model": outcome["best_model"], "best_value": outcome["best_value"],
            "results": outcome["results"], "skipped": outcome["skipped"]}, f"train_agent: best {outcome['best_model']} ({outcome['best_value']:.3f})"


def evaluate_latest(db: Session, dataset_id: str) -> tuple[dict, str]:
    d = db.get(Dataset, dataset_id)
    if not d:
        return {"error": "Dataset not found."}, "eval_agent: no dataset"
    exp = db.query(Experiment).filter(Experiment.project_id == d.project_id).order_by(Experiment.created_at.desc()).first()
    if not exp:
        return {"error": "No trained experiment yet — train models first."}, "eval_agent: no experiment"
    runs = db.query(TrainingRun).filter(TrainingRun.experiment_id == exp.id).all()
    prep = db.query(PreprocessingConfig).filter(PreprocessingConfig.dataset_id == dataset_id).order_by(PreprocessingConfig.created_at.desc()).first()
    train_df = pd.read_csv(prep.train_path); test_df = pd.read_csv(prep.test_path)
    target = json.loads(prep.config_json)["target_column"]
    X_train, y_train = train_df.drop(columns=[target]).to_numpy(), train_df[target].to_numpy()
    X_test, y_test = test_df.drop(columns=[target]).to_numpy(), test_df[target].to_numpy()
    from app.core.config import settings
    evals = []
    for run in runs:
        model = load_model_file(Path(settings.storage_path) / "models" / exp.id / f"{run.model_name}.joblib")
        evals.append({"model": run.model_name, **evaluate_model(model, X_train, y_train, X_test, y_test, exp.task)})
    return {"experiment_id": exp.id, "evaluations": evals}, f"eval_agent: evaluated {len(evals)} model(s)"


def explain_best(db: Session, dataset_id: str) -> tuple[dict, str]:
    d = db.get(Dataset, dataset_id)
    if not d:
        return {"error": "Dataset not found."}, "explain_agent: no dataset"
    exp = db.query(Experiment).filter(Experiment.project_id == d.project_id).order_by(Experiment.created_at.desc()).first()
    if not exp:
        return {"error": "No trained experiment yet — train models first."}, "explain_agent: no experiment"
    runs = db.query(TrainingRun).filter(TrainingRun.experiment_id == exp.id).all()
    prep = db.query(PreprocessingConfig).filter(PreprocessingConfig.dataset_id == dataset_id).order_by(PreprocessingConfig.created_at.desc()).first()
    train_df = pd.read_csv(prep.train_path); test_df = pd.read_csv(prep.test_path)
    target = json.loads(prep.config_json)["target_column"]
    feature_names = [c for c in train_df.columns if c != target]
    # Best by stored test metrics
    best_run = max(runs, key=lambda r: json.loads(r.metrics_json).get("f1", json.loads(r.metrics_json).get("r2", -1e9)))
    from app.core.config import settings
    model = load_model_file(Path(settings.storage_path) / "models" / exp.id / f"{best_run.model_name}.joblib")
    X_train, y_train = train_df.drop(columns=[target]).to_numpy(), train_df[target].to_numpy()
    X_test, y_test = test_df.drop(columns=[target]).to_numpy(), test_df[target].to_numpy()
    result = explain_model(model, X_train, y_train, X_test, y_test, feature_names, exp.task)
    return {"model": best_run.model_name, **result}, f"explain_agent: explained {best_run.model_name}"

"""Delete helpers — cascade deletes with file cleanup.

Deleting a project/dataset/experiment/model must not leave orphaned DB rows
or orphaned files under storage/. The ORM relationships on Project cascade
the Dataset/Experiment rows, but they do NOT cover:
  - PreprocessingConfig rows (no relationship on Dataset),
  - TrainingRun / EvaluationMetric / ModelArtifact rows (no relationships),
  - files under storage/ (dataset folders, split/pipeline files, .joblib files),
  - assistant Conversations that reference a deleted project.

Cascade policy (documented in the UI confirm dialogs):
  - Project: deletes its datasets, experiments, registered models and
    assistant conversations, including all their files.
  - Dataset: deletes its preprocessing configs and stored files. Experiments
    trained from it stay listed, but their evaluation will report that the
    preprocessed splits are missing (existing 409 behaviour).
  - Experiment: deletes its training runs, metrics, registered artifacts
    and model files.
  - Model artifact: deletes the registry row and its .joblib file. The
    experiment stays, but that model can no longer be evaluated/downloaded.

File removal is best-effort (a missing file is not an error); DB deletes
always happen so the API never reports success while rows remain.
"""
import shutil
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.models import (
    AgentExecution,
    Conversation,
    Dataset,
    EvaluationMetric,
    Experiment,
    Message,
    ModelArtifact,
    PreprocessingConfig,
    Project,
    TrainingRun,
)


def _remove_file(path: str | None) -> None:
    if not path:
        return
    try:
        p = Path(path)
        if p.is_file():
            p.unlink()
    except OSError:
        pass


def _remove_dir(path: Path) -> None:
    try:
        if path.is_dir():
            shutil.rmtree(path)
    except OSError:
        pass


def delete_model_artifact_record(db: Session, artifact: ModelArtifact) -> None:
    """Delete one registry row and its stored .joblib file."""
    _remove_file(artifact.file_path)
    db.delete(artifact)


def delete_dataset_record(db: Session, dataset: Dataset) -> None:
    """Delete a dataset, its preprocessing configs + files, and its storage folder."""
    for cfg in db.query(PreprocessingConfig).filter(PreprocessingConfig.dataset_id == dataset.id).all():
        _remove_file(cfg.train_path)
        _remove_file(cfg.test_path)
        _remove_file(cfg.pipeline_path)
        db.delete(cfg)
    _remove_dir(Path(settings.storage_path) / "datasets" / dataset.id)
    db.delete(dataset)


def delete_experiment_record(db: Session, exp: Experiment) -> None:
    """Delete an experiment, its runs/metrics/artifacts and its model files."""
    runs = db.query(TrainingRun).filter(TrainingRun.experiment_id == exp.id).all()
    for run in runs:
        db.query(EvaluationMetric).filter(EvaluationMetric.training_run_id == run.id).delete()
        db.delete(run)
    for artifact in db.query(ModelArtifact).filter(ModelArtifact.experiment_id == exp.id).all():
        delete_model_artifact_record(db, artifact)
    _remove_dir(Path(settings.storage_path) / "models" / exp.id)
    db.delete(exp)


def delete_project_record(db: Session, project: Project) -> None:
    """Delete a project and everything under it (datasets, experiments, models, chats)."""
    for dataset in db.query(Dataset).filter(Dataset.project_id == project.id).all():
        delete_dataset_record(db, dataset)
    for exp in db.query(Experiment).filter(Experiment.project_id == project.id).all():
        delete_experiment_record(db, exp)
    for conv in db.query(Conversation).filter(Conversation.project_id == project.id).all():
        db.query(Message).filter(Message.conversation_id == conv.id).delete()
        db.query(AgentExecution).filter(AgentExecution.conversation_id == conv.id).delete()
        db.delete(conv)
    db.delete(project)

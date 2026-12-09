"""Phase 3 — relational models (full set from SYSTEM_ARCHITECTURE).

Tables used in Phase 3: users, projects, datasets.
Tables for later phases are defined now so migrations stay stable:
experiments, training_runs, model_artifacts, model_versions,
evaluation_metrics, conversations, messages, agent_executions,
background_jobs, reports, preprocessing_configs, dataset_profiles.
Large files live in storage/, DB holds only metadata references.
"""
import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


def _id() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=_id)
    email: Mapped[str] = mapped_column(String, unique=True, index=True)
    name: Mapped[str] = mapped_column(String, default="Dani")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    projects: Mapped[list["Project"]] = relationship(back_populates="owner")


class Project(Base):
    __tablename__ = "projects"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=_id)
    name: Mapped[str] = mapped_column(String(200), index=True)
    description: Mapped[str] = mapped_column(Text, default="")
    owner_id: Mapped[str | None] = mapped_column(String, ForeignKey("users.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    owner: Mapped["User | None"] = relationship(back_populates="projects")
    datasets: Mapped[list["Dataset"]] = relationship(back_populates="project", cascade="all, delete-orphan")
    experiments: Mapped[list["Experiment"]] = relationship(back_populates="project", cascade="all, delete-orphan")


class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=_id)
    project_id: Mapped[str] = mapped_column(String, ForeignKey("projects.id"), index=True)
    name: Mapped[str] = mapped_column(String(300))
    # Phase 4 fills these: file upload, rows/columns, profile. Phase 3 = metadata only.
    filename: Mapped[str] = mapped_column(String(500), default="")
    file_path: Mapped[str] = mapped_column(String(1000), default="")
    file_type: Mapped[str] = mapped_column(String(20), default="csv")
    rows: Mapped[int] = mapped_column(Integer, default=0)
    columns_count: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(50), default="registered")
    profile_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    project: Mapped["Project"] = relationship(back_populates="datasets")


class PreprocessingConfig(Base):
    """Phase 5 — one saved preprocessing run per dataset (config + result summary)."""
    __tablename__ = "preprocessing_configs"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=_id)
    dataset_id: Mapped[str] = mapped_column(String, ForeignKey("datasets.id"), index=True)
    config_json: Mapped[str] = mapped_column(Text, default="{}")
    summary_json: Mapped[str] = mapped_column(Text, default="{}")
    train_path: Mapped[str] = mapped_column(String(1000), default="")
    test_path: Mapped[str] = mapped_column(String(1000), default="")
    pipeline_path: Mapped[str] = mapped_column(String(1000), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class Experiment(Base):
    __tablename__ = "experiments"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=_id)
    project_id: Mapped[str] = mapped_column(String, ForeignKey("projects.id"), index=True)
    # The dataset this experiment actually trained on (smart features, Nov
    # 2026). Before this, evaluation/deployment/batch-predict resolved the
    # dataset as "newest in the project" — which broke the moment a
    # one-click fix created a newer, un-preprocessed copy (409). Nullable
    # so old experiments (created before this column) still load; lookups
    # fall back to the newest-dataset behaviour when it is NULL.
    dataset_id: Mapped[str | None] = mapped_column(String, ForeignKey("datasets.id"), nullable=True)
    name: Mapped[str] = mapped_column(String(300))
    task: Mapped[str] = mapped_column(String(50), default="classification")
    target_column: Mapped[str] = mapped_column(String(200), default="")
    status: Mapped[str] = mapped_column(String(50), default="created")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    project: Mapped["Project"] = relationship(back_populates="experiments")


class TrainingRun(Base):
    __tablename__ = "training_runs"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=_id)
    experiment_id: Mapped[str] = mapped_column(String, ForeignKey("experiments.id"), index=True)
    model_name: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(50), default="queued")
    metrics_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class ModelArtifact(Base):
    __tablename__ = "model_artifacts"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=_id)
    experiment_id: Mapped[str] = mapped_column(String, ForeignKey("experiments.id"), index=True)
    name: Mapped[str] = mapped_column(String(300))
    version: Mapped[str] = mapped_column(String(50), default="v1")
    file_path: Mapped[str] = mapped_column(String(1000), default="")
    status: Mapped[str] = mapped_column(String(50), default="registered")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class EvaluationMetric(Base):
    __tablename__ = "evaluation_metrics"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=_id)
    training_run_id: Mapped[str] = mapped_column(String, ForeignKey("training_runs.id"), index=True)
    metric_name: Mapped[str] = mapped_column(String(100))
    metric_value: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class Conversation(Base):
    __tablename__ = "conversations"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=_id)
    project_id: Mapped[str | None] = mapped_column(String, ForeignKey("projects.id"), nullable=True)
    title: Mapped[str] = mapped_column(String(300), default="AI Workspace")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class Message(Base):
    __tablename__ = "messages"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=_id)
    conversation_id: Mapped[str] = mapped_column(String, ForeignKey("conversations.id"), index=True)
    role: Mapped[str] = mapped_column(String(20))
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class AgentExecution(Base):
    __tablename__ = "agent_executions"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=_id)
    conversation_id: Mapped[str | None] = mapped_column(String, ForeignKey("conversations.id"), nullable=True)
    agent_name: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(50), default="started")
    log: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class BackgroundJob(Base):
    __tablename__ = "background_jobs"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=_id)
    job_type: Mapped[str] = mapped_column(String(100))
    status: Mapped[str] = mapped_column(String(50), default="queued")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class Report(Base):
    __tablename__ = "reports"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=_id)
    project_id: Mapped[str | None] = mapped_column(String, ForeignKey("projects.id"), nullable=True)
    kind: Mapped[str] = mapped_column(String(100))
    file_path: Mapped[str] = mapped_column(String(1000), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)

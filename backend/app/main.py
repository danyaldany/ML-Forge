"""MLForge AI — FastAPI entrypoint (Phase 3).

Local dev:  uvicorn app.main:app --reload --port 8000
DB: SQLite fallback (storage/mlforge.db) unless DATABASE_URL is Postgres.
"""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import assistant, datasets, deployment, evaluation, health, preprocessing, projects, registry, settings as settings_routes, training
from app.core.config import settings
from app.core.logging import logger
from app.database.base import Base, engine, migrate_sqlite_add_experiment_dataset_id
from app.database import models  # noqa: F401 — registers all tables


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fresh installs have no storage/ folder yet — create it so dataset
    # uploads / deployments / reports have somewhere to go (the DB file's
    # own parent folder is created in app/database/base.py).
    os.makedirs(settings.storage_path, exist_ok=True)
    Base.metadata.create_all(bind=engine)
    migrate_sqlite_add_experiment_dataset_id()
    logger.info("MLForge AI started | env=%s llm=%s", settings.app_env, settings.llm_provider)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(settings_routes.router, prefix="/api/v1")
app.include_router(projects.router, prefix="/api/v1")
app.include_router(datasets.router, prefix="/api/v1")
app.include_router(preprocessing.router, prefix="/api/v1")
app.include_router(training.router, prefix="/api/v1")
app.include_router(evaluation.router, prefix="/api/v1")
app.include_router(assistant.router, prefix="/api/v1")
app.include_router(registry.router, prefix="/api/v1")
app.include_router(deployment.router, prefix="/api/v1")


@app.get("/")
def root():
    return {"app": settings.app_name, "version": settings.app_version, "docs": "/docs"}

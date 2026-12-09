"""Phase 10 — Deployment automation endpoints.
POST /api/v1/deployment/package/{artifact_id} — generate the standalone
  prediction-API package (zip) for a registered model.
GET  /api/v1/deployment/package/{artifact_id}/download — download the zip.
This only GENERATES a package. Nothing is deployed externally — that needs
Dani's explicit approval (master prompt rule).
"""
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.base import get_db
from app.services.deployment_package import generate_package

router = APIRouter(prefix="/deployment", tags=["deployment"])


@router.post("/package/{artifact_id}")
def create_package(artifact_id: str, db: Session = Depends(get_db)):
    try:
        zip_path, info = generate_package(db, artifact_id)
    except ValueError as e:
        raise HTTPException(status_code=404 if "not found" in str(e) else 409, detail=str(e))
    return {**info, "download_url": f"/api/v1/deployment/package/{artifact_id}/download"}


@router.get("/package/{artifact_id}/download")
def download_package(artifact_id: str):
    zip_path = Path(settings.storage_path) / "deployments" / f"{artifact_id}.zip"
    if not zip_path.exists():
        raise HTTPException(status_code=404, detail="Package not generated yet — POST /package/{artifact_id} first.")
    return FileResponse(zip_path, filename=f"mlforge-deployment-{artifact_id[:8]}.zip", media_type="application/zip")

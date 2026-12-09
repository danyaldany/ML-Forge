"""Phase 4 — Dataset upload + intelligence / EDA.
Upload: CSV / Excel / JSON only, max 100 MB (settings.max_upload_mb).
Files are stored under storage/datasets/<dataset_id>/, DB holds metadata + profile JSON.
All profile numbers come from app.ml_engine.data_analysis.profiler (real pandas).
"""
import json
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse, Response
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.base import get_db
from app.database.models import Dataset, Experiment, Project, TrainingRun
from app.ml_engine.data_analysis.fix_plan import analyze_fixes, apply_fixes
from app.ml_engine.data_analysis.profiler import eda_report_markdown, load_dataframe, preview_rows, profile_file
from app.schemas.dataset import DatasetCreate, DatasetOut, FixApplyRequest, FixPreviewRequest
from app.services.cleanup import delete_dataset_record
from app.services.pdf_report import build_report_pdf

router = APIRouter(prefix="/datasets", tags=["datasets"])

ALLOWED = {".csv", ".xlsx", ".xls", ".json"}


def _storage_dir(dataset_id: str) -> Path:
    d = Path(settings.storage_path) / "datasets" / dataset_id
    d.mkdir(parents=True, exist_ok=True)
    return d


@router.post("/upload", response_model=DatasetOut, status_code=201)
async def upload_dataset(
    project_id: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(status_code=400, detail=f"File type not allowed: {suffix}. Allowed: {sorted(ALLOWED)}")
    # Create the dataset row first so we have an id / storage folder.
    d = Dataset(project_id=project_id, name=file.filename or "dataset", file_type=suffix.lstrip("."), status="uploading")
    db.add(d)
    db.commit()
    db.refresh(d)
    try:
        dest_dir = _storage_dir(d.id)
        dest = dest_dir / (file.filename or f"dataset{suffix}")
        size = 0
        max_bytes = settings.max_upload_mb * 1024 * 1024
        with dest.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(status_code=413, detail=f"File too large — max {settings.max_upload_mb} MB")
                out.write(chunk)
        profile = profile_file(dest)
        d.filename = file.filename or dest.name
        d.file_path = str(dest)
        d.rows = profile["shape"]["rows"]
        d.columns_count = profile["shape"]["columns"]
        d.profile_json = json.dumps(profile)
        d.status = "profiled"
        db.commit()
        db.refresh(d)
        return d
    except HTTPException:
        db.delete(d)
        db.commit()
        raise
    except Exception as e:
        db.delete(d)
        db.commit()
        raise HTTPException(status_code=400, detail=f"Could not read dataset: {e}")


@router.post("", response_model=DatasetOut, status_code=201)
def create_dataset(payload: DatasetCreate, db: Session = Depends(get_db)):
    project = db.get(Project, payload.project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    d = Dataset(project_id=payload.project_id, name=payload.name.strip(), file_type=payload.file_type, status="registered")
    db.add(d)
    db.commit()
    db.refresh(d)
    return d


@router.get("", response_model=list[DatasetOut])
def list_datasets(project_id: str | None = None, db: Session = Depends(get_db)):
    q = db.query(Dataset)
    if project_id:
        q = q.filter(Dataset.project_id == project_id)
    return q.order_by(Dataset.created_at.desc()).all()


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: str, db: Session = Depends(get_db)):
    d = db.get(Dataset, dataset_id)
    if not d:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return d


@router.delete("/{dataset_id}", status_code=204)
def delete_dataset(dataset_id: str, db: Session = Depends(get_db)):
    """Delete a dataset, its preprocessing configs/files and its storage folder."""
    d = db.get(Dataset, dataset_id)
    if not d:
        raise HTTPException(status_code=404, detail="Dataset not found")
    delete_dataset_record(db, d)
    db.commit()
    return None


@router.get("/{dataset_id}/profile")
def get_profile(dataset_id: str, db: Session = Depends(get_db)):
    d = db.get(Dataset, dataset_id)
    if not d:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if not d.file_path or d.status != "profiled":
        raise HTTPException(status_code=409, detail="Dataset has no profile yet — upload a file first (Phase 4).")
    return json.loads(d.profile_json or "{}")


@router.get("/{dataset_id}/preview")
def get_preview(dataset_id: str, limit: int = 10, db: Session = Depends(get_db)):
    d = db.get(Dataset, dataset_id)
    if not d:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if not d.file_path:
        raise HTTPException(status_code=409, detail="Dataset has no file yet.")
    return {"dataset_id": d.id, "rows": preview_rows(d.file_path, limit=limit)}


@router.get("/{dataset_id}/eda-report", response_class=PlainTextResponse)
def get_eda_report(dataset_id: str, db: Session = Depends(get_db)):
    d = db.get(Dataset, dataset_id)
    if not d:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if d.status != "profiled":
        raise HTTPException(status_code=409, detail="Dataset has no profile yet.")
    profile = json.loads(d.profile_json or "{}")
    return eda_report_markdown(d.name, profile)


def _latest_stored_evaluations(db: Session, dataset: Dataset) -> list[dict]:
    """Stored test metrics of the latest experiment for this dataset.
    Reads TrainingRun rows only — never re-trains or re-evaluates."""
    exp = (db.query(Experiment).filter(Experiment.dataset_id == dataset.id)
           .order_by(Experiment.created_at.desc()).first())
    if not exp:
        exp = (db.query(Experiment).filter(Experiment.project_id == dataset.project_id)
               .order_by(Experiment.created_at.desc()).first())
    if not exp:
        return []
    out = []
    for run in db.query(TrainingRun).filter(TrainingRun.experiment_id == exp.id).all():
        try:
            metrics = json.loads(run.metrics_json or "{}")
        except json.JSONDecodeError:
            metrics = {}
        out.append({"model": run.model_name, "test_metrics": metrics})
    return out


@router.get("/{dataset_id}/report.pdf")
def get_report_pdf(dataset_id: str, db: Session = Depends(get_db)):
    """PDF report — EDA profile + latest stored evaluation, real data only.
    Available on the Reports page and EDA Studio."""
    d = db.get(Dataset, dataset_id)
    if not d:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if d.status != "profiled":
        raise HTTPException(status_code=409, detail="Dataset has no profile yet.")
    profile = json.loads(d.profile_json or "{}")
    pdf = build_report_pdf(d.name, profile, _latest_stored_evaluations(db, d),
                           version=settings.app_version)
    safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in Path(d.name).stem) or "report"
    return Response(content=pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{safe_name}-report.pdf"'})


@router.post("/{dataset_id}/fix/preview")
def fix_preview(dataset_id: str, payload: FixPreviewRequest, db: Session = Depends(get_db)):
    """One-click dataset fix (smart features, Nov 2026): analyse the dataset
    with the existing guards and return the proposed fixes — nothing is
    changed yet. The user reviews the preview, then applies it."""
    d = db.get(Dataset, dataset_id)
    if not d:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if not d.file_path or d.status != "profiled":
        raise HTTPException(status_code=409, detail="Dataset has no file/profile yet — upload first.")
    try:
        df = load_dataframe(d.file_path)
        return analyze_fixes(df, payload.target_column, payload.task)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{dataset_id}/fix/apply")
def fix_apply(dataset_id: str, payload: FixApplyRequest, db: Session = Depends(get_db)):
    """Apply the selected fixes from a preview plan. Creates a NEW cleaned
    dataset (new file + new dataset row) — the original is untouched."""
    d = db.get(Dataset, dataset_id)
    if not d:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if not d.file_path or d.status != "profiled":
        raise HTTPException(status_code=409, detail="Dataset has no file/profile yet — upload first.")
    try:
        df = load_dataframe(d.file_path)
        plan = analyze_fixes(df, payload.target_column, payload.task)
        clean, summary = apply_fixes(df, plan, payload.fix_ids, payload.balance)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    # Save the cleaned frame as a NEW dataset (same project, own file).
    base_name = Path(d.filename or d.name).stem
    new_name = f"{base_name}_fixed.csv"
    new = Dataset(project_id=d.project_id, name=new_name, file_type="csv", status="uploading")
    db.add(new)
    db.commit()
    db.refresh(new)
    try:
        dest_dir = _storage_dir(new.id)
        dest = dest_dir / new_name
        clean.to_csv(dest, index=False)
        profile = profile_file(dest)
        new.filename = new_name
        new.file_path = str(dest)
        new.rows = profile["shape"]["rows"]
        new.columns_count = profile["shape"]["columns"]
        new.profile_json = json.dumps(profile)
        new.status = "profiled"
        db.commit()
        db.refresh(new)
    except Exception as e:
        db.delete(new)
        db.commit()
        raise HTTPException(status_code=400, detail=f"Could not save fixed dataset: {e}")
    return {"dataset": DatasetOut.model_validate(new), "summary": summary,
            "original_dataset_id": d.id}

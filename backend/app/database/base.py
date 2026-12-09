import os

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.core.config import settings


def _ensure_sqlite_parent_dir(url: str) -> None:
    """Create the parent folder of a SQLite file before SQLAlchemy opens it.

    SQLite can create the database FILE, but not a missing parent folder —
    on a fresh install (no storage/ yet) startup crashed with
    ``sqlite3.OperationalError: unable to open database file``. Resolve the
    path exactly the way SQLite does (relative to the current working dir)
    and create it. No-op for :memory: and non-SQLite URLs.
    """
    if not url.startswith("sqlite:///"):
        return
    path = url[len("sqlite:///"):]
    if path in ("", ":memory:"):
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


_ensure_sqlite_parent_dir(settings.database_url)

# SQLite needs check_same_thread=False; Postgres does not.
connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


def migrate_sqlite_add_experiment_dataset_id() -> None:
    """Lightweight migration (smart features, Nov 2026): experiments now
    record the dataset they trained on, so evaluation / deployment / batch
    predict resolve the TRAINED dataset instead of the newest one in the
    project (a one-click fix creates a newer, un-preprocessed copy that
    used to break evaluation with a 409). SQLite only; no-op when the
    column already exists or the DB is not SQLite. ALTER TABLE ADD COLUMN
    is safe on existing data (NULL for old rows — lookups fall back to the
    old newest-dataset behaviour)."""
    if not settings.database_url.startswith("sqlite"):
        return
    from sqlalchemy import inspect, text
    with engine.begin() as conn:
        cols = [c["name"] for c in inspect(conn).get_columns("experiments")]
        if "dataset_id" not in cols:
            conn.execute(text("ALTER TABLE experiments ADD COLUMN dataset_id VARCHAR"))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

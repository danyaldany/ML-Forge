"""Phase 3 — TestClient does not always run lifespan, so create tables explicitly."""
import os

os.environ.setdefault("DATABASE_URL", "sqlite:///./test-phase3.db")

from app.database.base import Base, engine  # noqa: E402
from app.database import models  # noqa: E402,F401

Base.metadata.drop_all(bind=engine)
Base.metadata.create_all(bind=engine)

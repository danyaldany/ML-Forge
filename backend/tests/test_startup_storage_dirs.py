"""Fresh-install regression test: startup must create the SQLite parent
folder and the storage folder instead of crashing with
``sqlite3.OperationalError: unable to open database file`` (reported by
Dani on a fresh Windows extract, 15 Nov 2026 — no storage/ folder yet).
"""
from __future__ import annotations

import os

from app.database.base import _ensure_sqlite_parent_dir


def test_sqlite_parent_dir_created(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "a" / "b" / "mlforge.db"
    assert not target.parent.exists()
    _ensure_sqlite_parent_dir(f"sqlite:///./a/b/mlforge.db")
    assert target.parent.is_dir()
    # Idempotent on a second call.
    _ensure_sqlite_parent_dir(f"sqlite:///./a/b/mlforge.db")
    assert target.parent.is_dir()


def test_sqlite_absolute_path_created(tmp_path):
    target = tmp_path / "deep" / "db.sqlite3"
    _ensure_sqlite_parent_dir(f"sqlite:///{target}")
    assert target.parent.is_dir()


def test_memory_and_postgres_are_noops(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _ensure_sqlite_parent_dir("sqlite:///:memory:")
    _ensure_sqlite_parent_dir("postgresql://user:pass@localhost:5432/mlforge")
    assert list(tmp_path.iterdir()) == []
    # Relative path resolution honours the current working directory.
    assert os.path.abspath("./storage/mlforge.db").startswith(str(tmp_path))

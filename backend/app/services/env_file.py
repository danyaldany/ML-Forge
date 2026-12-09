"""Setup features (Nov 2026) — safe read/write of backend/.env values.

Only used for the Gemini API key (Settings page). The key is never logged
and never returned by any endpoint; this module only touches the file.
The backend/.env path is resolved from this file's location, not from the
process working directory, so it works under uvicorn and under Docker.
"""
from __future__ import annotations

from pathlib import Path

# app/services/env_file.py -> parents: [0]=services [1]=app [2]=backend
BACKEND_DIR = Path(__file__).resolve().parents[2]
ENV_PATH = BACKEND_DIR / ".env"


def read_env_value(key: str) -> str | None:
    if not ENV_PATH.exists():
        return None
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith(f"{key}="):
            return line.split("=", 1)[1].strip().strip('"').strip("'") or None
    return None


def set_env_value(key: str, value: str) -> None:
    """Insert or replace `KEY=value` in backend/.env. File is created with
    mode 0600 when missing (keys must not be world-readable)."""
    lines: list[str] = []
    replaced = False
    if ENV_PATH.exists():
        lines = ENV_PATH.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    for line in lines:
        if line.strip().startswith(f"{key}="):
            if not replaced:
                out.append(f"{key}={value}")
                replaced = True
            # drop any duplicate KEY= lines
        else:
            out.append(line)
    if not replaced:
        out.append(f"{key}={value}")
    ENV_PATH.write_text("\n".join(out) + "\n", encoding="utf-8")
    try:
        ENV_PATH.chmod(0o600)
    except OSError:
        pass


def remove_env_value(key: str) -> None:
    if not ENV_PATH.exists():
        return
    lines = [ln for ln in ENV_PATH.read_text(encoding="utf-8").splitlines()
             if not ln.strip().startswith(f"{key}=")]
    ENV_PATH.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

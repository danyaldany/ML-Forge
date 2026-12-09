"""Setup features (Nov 2026) — Settings API: LLM key status + Gemini key.

The key is NEVER returned by any endpoint and never logged. POST writes it
to backend/.env (mode 0600) and updates the in-memory settings, so no
restart is needed. DELETE removes it. Status only reports whether a key
is configured (boolean), never its value.
"""
from fastapi import APIRouter
from pydantic import BaseModel, field_validator

from app.core.config import settings
from app.services.env_file import remove_env_value, set_env_value

router = APIRouter(prefix="/settings", tags=["settings"])

MIN_KEY_LENGTH = 20


class GeminiKeyRequest(BaseModel):
    key: str

    @field_validator("key")
    @classmethod
    def _clean(cls, v: str) -> str:
        v = (v or "").strip()
        if len(v) < MIN_KEY_LENGTH or any(ch.isspace() for ch in v):
            raise ValueError("That does not look like a Gemini API key — it should be a long key with no spaces (get one at https://aistudio.google.com/app/apikey).")
        return v


@router.get("/llm-status")
def llm_status():
    return {
        "provider": settings.llm_provider,
        "model": settings.gemini_model,
        "gemini_configured": bool(settings.gemini_api_key),
        "openai_configured": bool(settings.openai_api_key),
    }


@router.post("/gemini-key")
def set_gemini_key(payload: GeminiKeyRequest):
    set_env_value("GEMINI_API_KEY", payload.key)
    settings.gemini_api_key = payload.key
    return {"gemini_configured": True,
            "message": "Gemini API key saved to backend/.env — the AI Workspace assistant can now explain your data."}


@router.delete("/gemini-key")
def delete_gemini_key():
    remove_env_value("GEMINI_API_KEY")
    settings.gemini_api_key = ""
    return {"gemini_configured": False,
            "message": "Gemini API key removed. The assistant will use real backend tools only until a key is set again."}

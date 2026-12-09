from fastapi import APIRouter

from app.core.config import settings

router = APIRouter()


@router.get("/health")
def health():
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "env": settings.app_env,
        "llm_provider": settings.llm_provider,
        "llm_configured": bool(settings.gemini_api_key or settings.openai_api_key),
        "gemini_model": settings.gemini_model,
    }

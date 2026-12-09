"""Phase 3 — settings from .env. LLM keys optional; core ML works without them."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "MLForge AI"
    # Single source of truth for the version shown in the UI and /health.
    # v1.1.1 = v1.1.0 + deployment-package encoding fix (20 Nov 2026):
    # generated app.py/streamlit_app.py are pure ASCII now, so a Windows
    # backend can no longer write a cp1252 byte that breaks uvicorn.
    app_version: str = "1.1.1"
    app_env: str = "development"
    app_secret_key: str = "change-me-to-a-long-random-secret"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    frontend_url: str = "http://localhost:3000"
    cors_origins: str = "http://localhost:3000"

    # SQLite fallback for local dev; Postgres via DATABASE_URL in Docker / prod
    database_url: str = "sqlite:///./storage/mlforge.db"
    redis_url: str = "redis://localhost:6379/0"
    mlflow_tracking_uri: str = "http://localhost:5000"
    storage_path: str = "./storage"
    max_upload_mb: int = 100

    # LLM — Gemini primary (Dani, 13 Nov 2026). Empty = assistant disabled, core ML still works.
    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    openai_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"

    max_concurrent_training_jobs: int = 1
    training_timeout_seconds: int = 600

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()

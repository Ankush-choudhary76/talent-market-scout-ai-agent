"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized settings for Talent Market Scout."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM settings
    llm_provider: str = "groq"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    google_api_key: str = ""
    # Gemini is not an implemented provider in this project.
    gemini_model: str = ""

    @field_validator("groq_model")
    @classmethod
    def migrate_retired_groq_model(cls, model: str) -> str:
        return {
            "llama-3.3-70b-versatile": "openai/gpt-oss-120b",
            "llama-3.1-8b-instant": "openai/gpt-oss-20b",
            "qwen/qwen3.6-27b": "qwen/qwen3.8-27b",
        }.get(model.strip(), model.strip())

    # Jobs API provider ("jobicy" or "adzuna")
    jobs_provider: str = "jobicy"
    adzuna_app_id: str = ""
    adzuna_app_key: str = ""
    adzuna_default_country: str = "in"

    # Agent & operational settings
    log_level: str = "INFO"
    api_timeout_seconds: int = 15
    min_sufficient_postings: int = 15
    max_broadening_retries: int = 2
    batch_size_threshold: int = 200
    default_target_postings: int = 50


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()

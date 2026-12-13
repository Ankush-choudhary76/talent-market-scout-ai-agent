"""Application configuration loaded from environment variables."""

from functools import lru_cache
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
    groq_model: str = "llama-3.3-70b-versatile"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    google_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"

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

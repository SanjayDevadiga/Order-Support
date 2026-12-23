from __future__ import annotations

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        case_sensitive=False,
        extra="ignore",
    )

    llm_provider: str = "fake"

    gemini_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    gemini_model: str = "gemini-2.0-flash"

    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-haiku-5-5"

    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-5-nano"

    ollama_model: str = "llama3.2"
    ollama_base_url: str = "http://localhost:11434"

    orders_agent_discovery_url: str = "http://127.0.0.1:8001"
    chat_db_path: Path = Path("data/checkpoints.sqlite")
    database_url: str | None = None
    store_url: str = "http://127.0.0.1:8000"
    agent_public_url: str = "http://127.0.0.1:8001"
    orchestrator_url: str = "http://127.0.0.1:8002"

"""Application settings, loaded from environment variables and `.env`.

Names and defaults mirror `.env.example` exactly. API keys are `SecretStr`, so they are
never shown in reprs or logs; read them with `.get_secret_value()` only where a client needs them.
"""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
        env_ignore_empty=True,  # "SCRIBE_LANGUAGE_CODE=" in .env means "use the default"
    )

    # --- API keys ---
    GEMINI_API_KEY: SecretStr = SecretStr("")
    GROQ_API_KEY: SecretStr = SecretStr("")
    ELEVENLABS_API_KEY: SecretStr = SecretStr("")
    OPENROUTER_API_KEY: SecretStr = SecretStr("")

    # --- Models ---
    LLM_PRIMARY: Literal["gemini", "groq"] = "gemini"
    ROUTER_MODEL: str = "gemini-3.1-flash-lite"
    ANSWER_MODEL: str = "gemini-3.1-flash-lite"
    SUMMARY_MODEL: str = "gemini-3.1-flash-lite"
    WRITER_MODEL: str = "gemini-3.1-flash-lite"
    GROQ_FALLBACK_MODEL: str = "openai/gpt-oss-120b"
    OPENROUTER_FALLBACK_MODELS: str = "meta/muse-ember-1.1:free,z-ai/glm-5.3:free"
    STT_MODEL: str = "scribe_v3"
    STT_FALLBACK_MODEL: str = "whisper-large-v3-turbo"
    # Speech-to-text: which provider runs first (the other is the fallback), and options.
    # Empty = the provider's default (Scribe and Whisper then detect the language).
    STT_PRIMARY: Literal["elevenlabs", "groq"] = "elevenlabs"
    SCRIBE_LANGUAGE_CODE: str | None = None
    SCRIBE_TEMPERATURE: float | None = None
    SCRIBE_NO_VERBATIM: bool | None = None
    WHISPER_LANGUAGE: str | None = None
    WHISPER_PROMPT: str | None = None
    EMBEDDING_MODEL: str = "BAAI/bge-m3"

    # --- Storage ---
    DATABASE_URL: str = "sqlite:///./data/dms.db"
    CHROMA_DIR: str = "./data/chroma"
    AUDIT_LOG_PATH: str = "./logs/audit.jsonl"

    # --- Behaviour ---
    ROUTER_CONFIDENCE_THRESHOLD: float = 0.70
    RETRIEVAL_TOP_K: int = 10
    RETRIEVAL_FINAL_K: int = 4
    RETRIEVAL_MIN_SCORE: float = 0.59  # calibrated on data/eval/retrieval_check.yaml
    LLM_TIMEOUT_SECONDS: float = 20
    LLM_MAX_RETRIES: int = 2
    LOG_MESSAGES: bool = True
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    APP_ENV: str = "development"
    AUTO_SEND_TRANSCRIPT: bool = True
    PRELOAD_EMBEDDINGS: bool = True

    @property
    def openrouter_fallback_models(self) -> list[str]:
        return [m.strip() for m in self.OPENROUTER_FALLBACK_MODELS.split(",") if m.strip()]

    def has_key(self, name: Literal["gemini", "groq", "elevenlabs", "openrouter"]) -> bool:
        """True if the key is configured (non-empty). Never exposes the value."""
        key: SecretStr = getattr(self, f"{name.upper()}_API_KEY")
        return bool(key.get_secret_value().strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()

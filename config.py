"""Centralized configuration, logging, and research mode definitions for Searchentic."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env file if present without overriding explicit process environment variables
load_dotenv(override=False)

BASE_DIR = Path(__file__).resolve().parent


class ResearchModeProfile(BaseModel):
    """Configurable budget and scope profile for a research depth mode."""

    name: Literal["quick", "standard", "deep"]
    max_initial_subtopics: int = Field(ge=1, le=20)
    max_initial_web_queries: int = Field(ge=1, le=20)
    max_initial_academic_queries: int = Field(ge=0, le=15)
    target_total_sources: int = Field(ge=1, le=100)
    max_refinement_attempts: int = Field(ge=0, le=10)
    max_api_calls: int = Field(ge=5, le=200)
    max_tokens: int = Field(ge=5000, le=1_000_000)


DEFAULT_RESEARCH_MODES: dict[str, ResearchModeProfile] = {
    "quick": ResearchModeProfile(
        name="quick",
        max_initial_subtopics=3,
        max_initial_web_queries=3,
        max_initial_academic_queries=1,
        target_total_sources=5,
        max_refinement_attempts=1,
        max_api_calls=18,
        max_tokens=50_000,
    ),
    "standard": ResearchModeProfile(
        name="standard",
        max_initial_subtopics=5,
        max_initial_web_queries=5,
        max_initial_academic_queries=3,
        target_total_sources=12,
        max_refinement_attempts=2,
        max_api_calls=40,
        max_tokens=150_000,
    ),
    "deep": ResearchModeProfile(
        name="deep",
        max_initial_subtopics=8,
        max_initial_web_queries=8,
        max_initial_academic_queries=5,
        target_total_sources=25,
        max_refinement_attempts=3,
        max_api_calls=75,
        max_tokens=300_000,
    ),
}

SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "tr": "Turkish",
}

DEFAULT_MODELS_BY_PROVIDER: dict[str, str] = {
    "gemini": "gemini-3-flash-preview",
    "openai": "gpt-4o-mini",
    "groq": "openai/gpt-oss-120b",
    "ollama": "llama3.2",
    "mock": "mock-research-model",
}


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM settings
    llm_provider: Literal["gemini", "openai", "groq", "ollama", "mock"] = "gemini"
    llm_model: str = "gemini-3-flash-preview"
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=4096, ge=256, le=65536)
    llm_timeout_seconds: int = Field(default=120, ge=5, le=600)
    # Gemini 3 "thinking" depth. Lower = much faster; the agents make many short structured calls.
    llm_thinking_level: Literal["minimal", "low", "medium", "high"] | None = "low"
    # Backup LLM used automatically when the primary is out of quota or unusable
    llm_fallback_provider: Literal["gemini", "openai", "groq", "ollama"] | None = None
    llm_fallback_model: str | None = None

    # Secrets (masked via SecretStr; never exposed in logs/UI/exports)
    google_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None

    # Local / optional providers
    ollama_base_url: str = "http://localhost:11434"
    openalex_email: str | None = None

    # Database & paths
    database_url: str = f"sqlite:///{(BASE_DIR / 'researchai.db').as_posix()}"
    reports_dir: Path = BASE_DIR / "reports"

    # Research defaults
    default_research_depth: Literal["quick", "standard", "deep"] = "standard"
    default_output_language: Literal["en", "tr"] = "en"
    default_max_retries: int = Field(default=2, ge=0, le=10)
    enable_academic_search: bool = True
    enable_openalex: bool = False

    # Execution & resilience limits
    max_api_calls_per_run: int = Field(default=40, ge=5, le=500)
    max_tokens_per_run: int = Field(default=150_000, ge=5000, le=2_000_000)
    request_timeout_seconds: int = Field(default=30, ge=5, le=180)
    max_backoff_retries: int = Field(default=3, ge=0, le=10)

    # Optional pricing (USD per 1M tokens). Costs are only estimated when both are set,
    # because provider pricing changes and must not be guessed.
    llm_input_cost_per_million_tokens: float | None = Field(default=None, ge=0.0)
    llm_output_cost_per_million_tokens: float | None = Field(default=None, ge=0.0)

    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    @field_validator(
        "google_api_key",
        "gemini_api_key",
        "openai_api_key",
        "groq_api_key",
        "tavily_api_key",
        mode="before",
    )
    @classmethod
    def _empty_secret_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def get_google_api_key(self) -> str | None:
        """Return the Google/Gemini API key value if configured."""
        secret = self.google_api_key or self.gemini_api_key
        if secret is None:
            return None
        raw = secret.get_secret_value().strip()
        return raw or None

    def get_secret_value(self, key_name: str) -> str | None:
        """Safely retrieve a configured secret string by setting attribute name."""
        if key_name == "google_api_key":
            return self.get_google_api_key()
        secret = getattr(self, key_name, None)
        if isinstance(secret, SecretStr):
            raw = secret.get_secret_value().strip()
            return raw or None
        return None

    def get_mode_profile(
        self,
        depth: Literal["quick", "standard", "deep"] | None = None,
        max_retries_override: int | None = None,
    ) -> ResearchModeProfile:
        """Return a copy of the requested research mode profile with optional overrides."""
        target_depth = depth or self.default_research_depth
        profile = DEFAULT_RESEARCH_MODES[target_depth].model_copy(deep=True)
        if max_retries_override is not None:
            profile.max_refinement_attempts = max(0, max_retries_override)
        profile.max_api_calls = min(profile.max_api_calls, self.max_api_calls_per_run)
        profile.max_tokens = min(profile.max_tokens, self.max_tokens_per_run)
        return profile

    def has_provider_credentials(self, provider: str | None = None) -> bool:
        """Check whether the given provider has required credentials configured."""
        target = (provider or self.llm_provider).lower()
        if target == "gemini":
            return self.get_google_api_key() is not None
        if target == "openai":
            return self.get_secret_value("openai_api_key") is not None
        if target == "groq":
            return self.get_secret_value("groq_api_key") is not None
        if target in {"ollama", "mock"}:
            return True
        return False

    def secret_values(self) -> list[str]:
        """Configured API key values (used only to redact them from text)."""
        names = ("google_api_key", "gemini_api_key", "openai_api_key", "groq_api_key", "tavily_api_key")
        values: list[str] = []
        for name in names:
            secret = getattr(self, name, None)
            raw = secret.get_secret_value().strip() if isinstance(secret, SecretStr) else ""
            if len(raw) >= 8:
                values.append(raw)
        return values

    def redact(self, text: str) -> str:
        """Replace any configured API key value that appears in ``text``."""
        for secret in self.secret_values():
            text = text.replace(secret, "[REDACTED]")
        return text

    @property
    def pricing_configured(self) -> bool:
        return (
            self.llm_input_cost_per_million_tokens is not None
            and self.llm_output_cost_per_million_tokens is not None
        )

    def estimate_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float | None:
        """Estimate LLM cost from configured pricing; None when pricing is not configured."""
        if not self.pricing_configured:
            return None
        assert self.llm_input_cost_per_million_tokens is not None
        assert self.llm_output_cost_per_million_tokens is not None
        cost = (
            prompt_tokens * self.llm_input_cost_per_million_tokens
            + completion_tokens * self.llm_output_cost_per_million_tokens
        ) / 1_000_000
        return round(cost, 6)

    def safe_summary(self) -> dict[str, Any]:
        """Return a redacted configuration summary safe for logs, UI, and exports."""
        return {
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "llm_temperature": self.llm_temperature,
            "llm_max_tokens": self.llm_max_tokens,
            "default_research_depth": self.default_research_depth,
            "default_output_language": self.default_output_language,
            "default_max_retries": self.default_max_retries,
            "enable_academic_search": self.enable_academic_search,
            "enable_openalex": self.enable_openalex,
            "pricing_configured": self.pricing_configured,
            "credentials_configured": {
                "gemini": self.has_provider_credentials("gemini"),
                "openai": self.has_provider_credentials("openai"),
                "groq": self.has_provider_credentials("groq"),
                "tavily": self.get_secret_value("tavily_api_key") is not None,
                "ollama": bool(self.ollama_base_url),
            },
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application Settings instance."""
    return Settings()


def reload_settings() -> Settings:
    """Clear settings cache and reload from environment/.env."""
    get_settings.cache_clear()
    load_dotenv(override=False)
    return get_settings()


class SecretRedactingFilter(logging.Filter):
    """Logging filter that removes configured API key values from every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        secrets = get_settings().secret_values()
        if secrets:
            message = record.getMessage()
            redacted = message
            for secret in secrets:
                redacted = redacted.replace(secret, "[REDACTED]")
            if redacted != message:
                record.msg, record.args = redacted, ()
        return True


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configure structured root logging for Searchentic without leaking secrets."""
    resolved_level = (level or os.getenv("LOG_LEVEL") or "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, resolved_level, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    for handler in logging.getLogger().handlers:
        if not any(isinstance(f, SecretRedactingFilter) for f in handler.filters):
            handler.addFilter(SecretRedactingFilter())
    logger = logging.getLogger("researchai")
    logger.setLevel(getattr(logging, resolved_level, logging.INFO))
    return logger

"""UI preferences and session helpers shared by all Streamlit pages.

Preferences are stored in ``data/ui_settings.json`` (git-ignored). They never
contain API keys: credentials are read only from environment variables / .env.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

import streamlit as st
from pydantic import BaseModel, Field, ValidationError

from config import BASE_DIR, DEFAULT_MODELS_BY_PROVIDER, Settings, get_settings

logger = logging.getLogger("researchai.ui")

PREFERENCES_PATH = BASE_DIR / "data" / "ui_settings.json"
PROVIDERS = ("gemini", "openai", "groq", "ollama", "mock")
CURRENT_RESEARCH_KEY = "current_research_id"
RESEARCH_JOB_KEY = "research_job"  # the running ResearchJob of this browser session
LAST_SNAPSHOT_KEY = "last_snapshot"


class UIPreferences(BaseModel):
    """User-adjustable defaults for new research runs (no secrets)."""

    llm_provider: Literal["gemini", "openai", "groq", "ollama", "mock"] = "mock"
    llm_model: str = DEFAULT_MODELS_BY_PROVIDER["mock"]
    default_depth: Literal["quick", "standard", "deep"] = "standard"
    default_language: Literal["en", "tr"] = "en"
    max_retries_override: int | None = Field(default=None, ge=0, le=10)
    include_academic: bool = True
    include_openalex: bool = False
    offline_search: bool = False


def default_preferences(settings: Settings | None = None) -> UIPreferences:
    """Defaults from .env; fall back to the mock provider when no LLM key is configured."""
    cfg = settings or get_settings()
    provider = cfg.llm_provider if cfg.has_provider_credentials(cfg.llm_provider) else "mock"
    model = cfg.llm_model if provider == cfg.llm_provider else DEFAULT_MODELS_BY_PROVIDER[provider]
    return UIPreferences(
        llm_provider=provider,
        llm_model=model,
        default_depth=cfg.default_research_depth,
        default_language=cfg.default_output_language,
        include_academic=cfg.enable_academic_search,
        include_openalex=cfg.enable_openalex,
    )


def load_preferences(path: Path = PREFERENCES_PATH) -> UIPreferences:
    if path.exists():
        try:
            return UIPreferences.model_validate_json(path.read_text(encoding="utf-8"))
        except (ValidationError, OSError, json.JSONDecodeError) as exc:
            logger.warning("Ignoring invalid UI preferences file %s: %s", path, exc)
    return default_preferences()


def save_preferences(prefs: UIPreferences, path: Path = PREFERENCES_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(prefs.model_dump_json(indent=2), encoding="utf-8")
    return path


def get_preferences() -> UIPreferences:
    """Preferences for this browser session (loaded once, then kept in session state)."""
    if "ui_preferences" not in st.session_state:
        st.session_state["ui_preferences"] = load_preferences()
    return st.session_state["ui_preferences"]


def set_preferences(prefs: UIPreferences) -> None:
    st.session_state["ui_preferences"] = prefs


def credential_status(settings: Settings | None = None) -> dict[str, bool]:
    """Which providers have credentials configured (never the values themselves)."""
    cfg = settings or get_settings()
    return {
        "gemini": cfg.has_provider_credentials("gemini"),
        "openai": cfg.has_provider_credentials("openai"),
        "groq": cfg.has_provider_credentials("groq"),
        "ollama": True,
        "mock": True,
        "tavily": cfg.get_secret_value("tavily_api_key") is not None,
    }


def open_research(research_id: str) -> None:
    """Remember which stored session the Results page should display."""
    st.session_state[CURRENT_RESEARCH_KEY] = research_id

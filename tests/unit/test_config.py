"""Unit tests for centralized configuration and secret masking."""

from __future__ import annotations

import json

import pytest

from config import DEFAULT_RESEARCH_MODES, Settings


@pytest.mark.unit
def test_research_mode_profiles_match_specification(isolated_settings: Settings) -> None:
    quick = isolated_settings.get_mode_profile("quick")
    standard = isolated_settings.get_mode_profile("standard")
    deep = isolated_settings.get_mode_profile("deep")

    assert (quick.max_initial_subtopics, quick.max_initial_web_queries, quick.max_initial_academic_queries) == (3, 3, 1)
    assert (quick.target_total_sources, quick.max_refinement_attempts) == (5, 1)

    assert (standard.max_initial_subtopics, standard.max_initial_web_queries, standard.max_initial_academic_queries) == (5, 5, 3)
    assert (standard.target_total_sources, standard.max_refinement_attempts) == (12, 2)

    assert (deep.max_initial_subtopics, deep.max_initial_web_queries, deep.max_initial_academic_queries) == (8, 8, 5)
    assert (deep.target_total_sources, deep.max_refinement_attempts) == (25, 3)
    assert set(DEFAULT_RESEARCH_MODES.keys()) == {"quick", "standard", "deep"}


@pytest.mark.unit
def test_mode_profile_retry_override_and_budget_cap() -> None:
    settings = Settings(
        _env_file=None,
        max_api_calls_per_run=20,
        max_tokens_per_run=40_000,
    )
    deep = settings.get_mode_profile("deep", max_retries_override=4)
    assert deep.max_refinement_attempts == 4
    assert deep.max_api_calls == 20
    assert deep.max_tokens == 40_000


@pytest.mark.unit
def test_secrets_are_never_exposed_in_safe_summary() -> None:
    secret_value = "super-secret-gemini-key-12345"
    tavily_value = "tvly-secret-99999"
    settings = Settings(
        _env_file=None,
        google_api_key=secret_value,
        tavily_api_key=tavily_value,
    )

    summary = settings.safe_summary()
    serialized = json.dumps(summary)
    assert secret_value not in serialized
    assert tavily_value not in serialized
    assert summary["credentials_configured"]["gemini"] is True
    assert summary["credentials_configured"]["tavily"] is True
    assert settings.get_google_api_key() == secret_value


@pytest.mark.unit
def test_gemini_alias_fallback_and_empty_string_handling() -> None:
    settings = Settings(
        _env_file=None,
        google_api_key="   ",
        gemini_api_key="alias-gemini-key",
    )
    assert settings.google_api_key is None
    assert settings.get_google_api_key() == "alias-gemini-key"
    assert settings.has_provider_credentials("gemini") is True


def test_secret_values_are_redacted_from_errors_and_logs(monkeypatch, caplog) -> None:
    """Provider errors that echo an API key must not reach the DB, UI or logs."""
    import logging

    from config import SecretRedactingFilter, Settings, reload_settings
    from models.research import ResearchConfig
    from models.session import SessionStatus
    from services.research_service import build_snapshot_from_state

    fake_key = "tvly-FAKE-KEY-FOR-TESTS-0001"
    monkeypatch.setenv("TAVILY_API_KEY", fake_key)
    settings = Settings(_env_file=None)
    assert settings.redact(f"error for key {fake_key}") == "error for key [REDACTED]"

    snapshot = build_snapshot_from_state(
        {"error_logs": [f"Tavily 401 for api_key={fake_key}"]},
        ResearchConfig(query="redaction test"),
        status=SessionStatus.FAILED,
        duration_sec=0.1,
        settings=settings,
    )
    assert all(fake_key not in err for err in snapshot.error_logs)

    reload_settings()  # the logging filter reads the cached settings
    logger = logging.getLogger("researchai.test.redaction")
    handler_filter = SecretRedactingFilter()
    with caplog.at_level(logging.WARNING):
        caplog.handler.addFilter(handler_filter)
        logger.warning("request failed: %s", f"key={fake_key}")
        caplog.handler.removeFilter(handler_filter)
    assert fake_key not in caplog.text and "[REDACTED]" in caplog.text
    monkeypatch.delenv("TAVILY_API_KEY")
    reload_settings()

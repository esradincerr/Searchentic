"""Unit tests for LLM provider abstraction, factory, backoff, and JSON parsing."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage

from config import Settings
from models.research import ResearchPlan
from providers.alternative_providers import MockLLMProvider
from providers.gemini_provider import GeminiLLMProvider
from providers.llm_provider import (
    ProviderConfigurationError,
    ProviderInvocationError,
    ProviderRateLimitError,
    extract_json_object,
    extract_token_usage,
)
from providers.provider_factory import SUPPORTED_PROVIDERS, create_llm_provider


@pytest.mark.unit
def test_provider_factory_builds_mock_and_rejects_unknown(isolated_settings: Settings) -> None:
    provider = create_llm_provider(settings=isolated_settings, provider="mock")
    assert isinstance(provider, MockLLMProvider)
    assert provider.health_check() is True

    with pytest.raises(ProviderConfigurationError):
        create_llm_provider(settings=isolated_settings, provider="unknown_llm")

    assert "gemini" in SUPPORTED_PROVIDERS
    assert "mock" in SUPPORTED_PROVIDERS


@pytest.mark.unit
def test_gemini_provider_requires_api_key_without_leaking() -> None:
    provider = GeminiLLMProvider(api_key=None, model="gemini-2.5-flash")
    with pytest.raises(ProviderConfigurationError, match="GOOGLE_API_KEY"):
        provider.generate("Hello")


@pytest.mark.unit
def test_mock_provider_structured_output_and_usage(
    mock_llm_provider: MockLLMProvider,
    sample_research_plan: ResearchPlan,
) -> None:
    plan, meta = mock_llm_provider.generate_structured("Plan research", ResearchPlan)
    assert plan == sample_research_plan
    assert meta.provider == "mock"
    assert meta.total_tokens > 0
    assert len(mock_llm_provider.call_history) == 1


@pytest.mark.unit
def test_extract_json_object_and_token_usage_helpers() -> None:
    fenced = "Here is the output:\n```json\n{\"a\": 1, \"b\": \"ok\"}\n```"
    assert extract_json_object(fenced) == '{"a": 1, "b": "ok"}'

    msg = AIMessage(
        content="hi",
        usage_metadata={"input_tokens": 12, "output_tokens": 8, "total_tokens": 20},
    )
    assert extract_token_usage(msg) == (12, 8, 20)


@pytest.mark.unit
def test_backoff_retries_transient_rate_limit_and_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("providers.llm_provider.time.sleep", lambda _sec: None)

    provider = GeminiLLMProvider(api_key="fake-test-key", max_retries=2)
    mock_chat = MagicMock()
    mock_chat.invoke.side_effect = [
        RuntimeError("429 Resource exhausted"),
        AIMessage(content="Recovered response"),
    ]
    provider._chat_model = mock_chat

    resp = provider.generate("Test prompt")
    assert resp.content == "Recovered response"
    assert mock_chat.invoke.call_count == 2


@pytest.mark.unit
def test_backoff_raises_rate_limit_error_after_exhaustion(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("providers.llm_provider.time.sleep", lambda _sec: None)

    provider = GeminiLLMProvider(api_key="fake-test-key", max_retries=1)
    mock_chat = MagicMock()
    mock_chat.invoke.side_effect = RuntimeError("429 Too Many Requests")
    provider._chat_model = mock_chat

    with pytest.raises(ProviderRateLimitError):
        provider.generate("Test prompt")
    assert mock_chat.invoke.call_count == 2


@pytest.mark.unit
def test_non_transient_error_fails_immediately_without_retries() -> None:
    provider = GeminiLLMProvider(api_key="fake-test-key", max_retries=3)
    mock_chat = MagicMock()
    mock_chat.invoke.side_effect = ValueError("Invalid argument: unsupported parameter")
    provider._chat_model = mock_chat

    with pytest.raises(ProviderInvocationError):
        provider.generate("Test prompt")
    assert mock_chat.invoke.call_count == 1


# ---------------------------------------------------------------------------
# Regressions found with a live Gemini key (2026-11-29)
# ---------------------------------------------------------------------------


class _FailingChat:
    """Fake chat model whose every call raises ``error``; counts the calls."""

    def __init__(self, error: Exception) -> None:
        self.error = error
        self.calls = 0

    def invoke(self, _messages):
        self.calls += 1
        raise self.error

    def with_structured_output(self, _schema, include_raw=False):
        return self


def _provider_with(chat, max_retries: int = 3):
    from providers.llm_provider import BaseLLMProvider

    class _Provider(BaseLLMProvider):
        provider_name = "fake"

        def _build_chat_model(self):
            return chat

    return _Provider(model="fake-model", max_retries=max_retries)


def test_retired_model_fails_fast_without_retry_or_fallback() -> None:
    from models.research import ResearchPlan

    chat = _FailingChat(RuntimeError("404 NOT_FOUND. models/gemini-2.5-flash is no longer available to new users"))
    provider = _provider_with(chat)
    with pytest.raises(ProviderConfigurationError, match="LLM_MODEL"):
        provider.generate_structured("Research Question: x", ResearchPlan)
    assert chat.calls == 1  # no retries, no JSON-mode fallback call


def test_invalid_api_key_is_a_configuration_error() -> None:
    chat = _FailingChat(RuntimeError("400 API key not valid. Please pass a valid API key."))
    with pytest.raises(ProviderConfigurationError):
        _provider_with(chat).generate("hi")
    assert chat.calls == 1


def test_deadline_exceeded_is_retried_at_most_once(monkeypatch) -> None:
    from providers.llm_provider import ProviderTimeoutError

    monkeypatch.setattr("providers.llm_provider.time.sleep", lambda _s: None)
    chat = _FailingChat(RuntimeError("504 DEADLINE_EXCEEDED. Deadline expired before operation could complete."))
    with pytest.raises(ProviderTimeoutError):
        _provider_with(chat, max_retries=3).generate("hi")
    assert chat.calls == 2


def test_message_text_handles_content_block_lists() -> None:
    from langchain_core.messages import AIMessage

    from providers.llm_provider import message_text

    assert message_text(AIMessage(content="plain")) == "plain"
    blocks = AIMessage(content=[{"type": "text", "text": "Hello "}, {"type": "text", "text": "world"}])
    assert message_text(blocks) == "Hello world"


def test_thinking_level_only_applies_to_gemini_3_models() -> None:
    g3 = GeminiLLMProvider(api_key="test-key-not-real", model="gemini-3.5-flash", thinking_level="low")
    g25 = GeminiLLMProvider(api_key="test-key-not-real", model="gemini-2.5-flash", thinking_level="low")
    assert g3.thinking_config == {"thinking_level": "LOW"}
    assert g25.thinking_config is None
    assert GeminiLLMProvider(api_key="k", model="gemini-3.5-flash", thinking_level=None).thinking_config is None


def test_daily_quota_fails_fast_with_reset_time() -> None:
    from providers.llm_provider import ProviderRateLimitError

    chat = _FailingChat(RuntimeError(
        "429 RESOURCE_EXHAUSTED. Generate content requests per day limit exceeded on Free Tier. "
        "Please retry in 19h38m9.12s. 'retryDelay': '70689s'"
    ))
    with pytest.raises(ProviderRateLimitError, match=r"quota exhausted.*about 19h 38m"):
        _provider_with(chat).generate("hi")
    assert chat.calls == 1  # retrying a daily quota is pointless


def test_per_minute_rate_limit_waits_as_long_as_the_server_asks(monkeypatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("providers.llm_provider.time.sleep", sleeps.append)

    class _RecoveringChat(_FailingChat):
        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED rate limit per minute. 'retryDelay': '7s'")
            from langchain_core.messages import AIMessage

            return AIMessage(content="ok")

    chat = _RecoveringChat(RuntimeError())
    assert _provider_with(chat).generate("hi").content == "ok"
    assert chat.calls == 2
    assert 7.0 <= sleeps[0] <= 8.1


def test_groq_try_again_wording_is_honoured(monkeypatch) -> None:
    from providers.llm_provider import _retry_after_seconds

    exc = RuntimeError("Error code: 429 - Rate limit reached on tokens per minute (TPM). Please try again in 14.925s.")
    assert _retry_after_seconds(exc) == pytest.approx(14.925)


def test_section_cited_ids_are_derived_from_inline_citations() -> None:
    from agents.writer_agent import WriterAgent
    from models.report import BibliographyEntry, ReportSection

    bib = [BibliographyEntry(citation_number=1, source_id="WEB-001", title="t", url="https://a.org"),
           BibliographyEntry(citation_number=2, source_id="ACAD-001", title="p", url="https://arxiv.org/abs/1")]
    # The model put citation numbers into cited_source_ids (seen with gemini-3-flash-preview)
    sections = [ReportSection(heading="Intro", content="Claim [2]. Other [1, 2]. Bad [9].", cited_source_ids=["1", "2"])]
    fixed = WriterAgent.attach_cited_sources(sections, bib)
    assert fixed[0].cited_source_ids == ["ACAD-001", "WEB-001"]

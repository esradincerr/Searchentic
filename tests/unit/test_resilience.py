"""Resilience to free-tier quota exhaustion (seen with a live Gemini key, 2026-11-30)."""

from __future__ import annotations

import pytest

from models.evidence import AnalysisResult
from models.research import ResearchConfig
from providers.alternative_providers import MockLLMProvider
from providers.fallback_provider import FallbackLLMProvider
from providers.llm_provider import ProviderRateLimitError, ProviderTimeoutError, _is_configuration_error
from workflows.research_graph import run_multi_agent_research
from tools.academic_search import MockAcademicSearchClient
from tools.web_search import MockWebSearchClient

pytestmark = pytest.mark.unit

QUOTA_MSG = (
    "Error calling model 'gemini-3-flash-preview' (RESOURCE_EXHAUSTED): 429 RESOURCE_EXHAUSTED. "
    "Quota exceeded for metric generate_content_free_tier_requests, limit: 20. 'retryDelay': '64036s' id 1403998"
)


class QuotaExhaustedLLM(MockLLMProvider):
    def __init__(self, fail_on: tuple[str, ...] = ()) -> None:
        super().__init__(model="primary-model", auto_demo=True)
        self.provider_name = "gemini"
        self.fail_on = fail_on
        self.calls = 0

    def generate_structured(self, prompt, schema, system_prompt=None):
        self.calls += 1
        if not self.fail_on or schema.__name__ in self.fail_on:
            raise ProviderRateLimitError(f"gemini quota exhausted for model 'primary-model'. {QUOTA_MSG}")
        return super().generate_structured(prompt, schema, system_prompt)


def test_quota_message_with_403_digits_is_not_a_configuration_error() -> None:
    assert _is_configuration_error(RuntimeError(QUOTA_MSG)) is False
    assert _is_configuration_error(RuntimeError("Error code: 404 - model_not_found")) is True


def test_fallback_provider_switches_on_quota_and_records_it() -> None:
    primary = QuotaExhaustedLLM()
    backup = MockLLMProvider(model="backup-model", auto_demo=True)
    llm = FallbackLLMProvider([primary, backup])
    config = ResearchConfig(query="LLM phishing detection effectiveness", llm_provider="mock", max_retries=0)

    state = run_multi_agent_research(config, llm, MockWebSearchClient(), MockAcademicSearchClient())

    assert state["final_report"] is not None
    assert primary.calls == 1  # disabled after the first quota error, never called again
    assert any("switched to mock/backup-model" in e for e in llm.events)


def test_writer_failure_still_produces_a_labelled_report_from_the_analysis() -> None:
    llm = QuotaExhaustedLLM(fail_on=("_WriterDraft",))
    config = ResearchConfig(query="LLM phishing detection effectiveness", llm_provider="mock", max_retries=0)

    state = run_multi_agent_research(config, llm, MockWebSearchClient(), MockAcademicSearchClient())

    report = state["final_report"]
    assert report is not None
    assert isinstance(state["analysis_result"], AnalysisResult)
    assert report.citation_validation.is_valid
    assert "[1" in report.markdown_content
    assert any("assembled automatically" in lim for lim in report.limitations)
    assert any("fallback report" in e for e in state["error_logs"])


class ScriptedLLM(MockLLMProvider):
    """Raises the given errors one after another, then answers normally."""

    def __init__(self, *errors: Exception) -> None:
        super().__init__(model="scripted", auto_demo=True)
        self.errors = list(errors)
        self.calls = 0

    def generate_structured(self, prompt, schema, system_prompt=None):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return super().generate_structured(prompt, schema, system_prompt)


def test_temporary_failures_get_a_second_chance_when_no_provider_is_left() -> None:
    primary, backup = ScriptedLLM(ProviderTimeoutError("timed out")), ScriptedLLM(ProviderRateLimitError("rate limit exceeded"))
    llm = FallbackLLMProvider([primary, backup])
    with pytest.raises(ProviderRateLimitError):
        llm.generate_structured("x", AnalysisResult)
    assert llm.generate_structured("x", AnalysisResult)[0] is not None
    assert (primary.calls, backup.calls) == (2, 1)


def test_exhausted_providers_report_the_real_error_and_are_not_called_again() -> None:
    primary, backup = QuotaExhaustedLLM(), QuotaExhaustedLLM()
    llm = FallbackLLMProvider([primary, backup])
    for _ in range(2):
        with pytest.raises(ProviderRateLimitError, match="quota exhausted"):
            llm.generate_structured("x", AnalysisResult)
    assert (primary.calls, backup.calls) == (1, 1)

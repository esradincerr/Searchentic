"""The report always explains how the research was done, using the run's real numbers."""

from __future__ import annotations

import pytest

from models.research import OutputLanguage, ResearchConfig
from providers.alternative_providers import MockLLMProvider
from tools.academic_search import MockAcademicSearchClient
from tools.web_search import MockWebSearchClient
from workflows.research_graph import run_multi_agent_research

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("language", "heading"), [(OutputLanguage.ENGLISH, "Research Methodology"),
                                                    (OutputLanguage.TURKISH, "Araştırma Yöntemi")])
def test_report_contains_factual_methodology_section(language, heading) -> None:
    config = ResearchConfig(query="Grid-scale battery storage barriers", llm_provider="mock", max_retries=0, language=language)
    state = run_multi_agent_research(config, MockLLMProvider(auto_demo=True), MockWebSearchClient(), MockAcademicSearchClient())

    report = state["final_report"]
    method = next(s for s in report.sections if s.heading == heading)
    assert str(len(state["web_sources"])) in method.content
    assert str(len(state["academic_sources"])) in method.content
    assert report.sections.index(method) == 1  # right after the introduction
    assert f"## {heading}" in report.markdown_content
    assert report.citation_validation.is_valid

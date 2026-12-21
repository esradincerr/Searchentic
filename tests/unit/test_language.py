"""The report language must reach every agent, every result tab and every export."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from agents.academic_agent import AcademicResearchAgent
from agents.web_research_agent import WebResearchAgent
from models.research import OutputLanguage, ResearchConfig, ResearchDepth
from models.source import SourceType
from providers.alternative_providers import MockLLMProvider
from services.export_service import export_json, export_markdown, export_pdf
from services.research_service import ResearchService, build_research_components
from tools.academic_search import MockAcademicSearchClient
from tools.localization import TURKISH, localize_heading, localize_snapshot, t, translate_message
from tools.web_search import BaseWebSearchClient, RawWebResult

ROOT = Path(__file__).resolve().parents[2]
# Common English words that cannot appear in a Turkish sentence
ENGLISH = re.compile(
    r"\b(the|and|with|from|for|of|are|is|was|web searches?|sources?|subtopics?|quer(?:y|ies)|claims?|iteration|"
    r"unknown|approved|coverage|report|findings?|unreferenced|executed|planned|generated|synthesized)\b",
    re.IGNORECASE,
)


def _turkish_run(settings, query: str = "Katı hal pilleri"):
    components = build_research_components(settings, provider="mock", use_mock_search=True)
    config = ResearchConfig(query=query, depth=ResearchDepth.QUICK, language=OutputLanguage.TURKISH, llm_provider="mock")
    return components, ResearchService(components, persist=False, settings=settings).run(config)


def test_every_agent_prompt_carries_the_output_language(isolated_settings) -> None:
    components, _ = _turkish_run(isolated_settings)
    calls = components.llm_provider.call_history
    assert {c["schema"] for c in calls} == {
        "ResearchPlan", "_WebEvidenceBatch", "_AcademicEvidenceBatch", "AnalysisResult", "CriticFeedback", "_WriterDraft",
    }
    assert all("OUTPUT LANGUAGE: Turkish (tr)" in c["prompt"] for c in calls)


def test_code_written_texts_of_a_turkish_session_are_turkish(isolated_settings) -> None:
    _, snapshot = _turkish_run(isolated_settings)
    view = localize_snapshot(snapshot)
    texts = [x for r in view.agent_executions for x in (r.current_task, r.output_summary)]
    texts += view.error_logs + view.report.limitations + view.report.citation_validation.warnings
    texts += [view.final_critic_feedback.rationale, view.analysis.overall_synthesis]
    texts += [s.heading for s in view.report.sections] + [ev.excerpt for ev in view.evidence]
    assert texts
    assert [x for x in texts if ENGLISH.search(x)] == []
    # The stored session itself is not modified
    assert snapshot.agent_executions[0].output_summary.startswith("Planned")


def test_english_sessions_are_unchanged(snapshot_factory) -> None:
    snapshot = snapshot_factory()
    assert localize_snapshot(snapshot) is snapshot
    assert t("Executive summary", "en") == "Executive summary"


@pytest.mark.parametrize("text", [
    "Planned 3 subtopics, 2 web queries, and 1 academic queries.",
    "Executed 2 web search call(s) and registered 5 unique source(s). Excluded 6 off-topic source(s): 'A'; 'B' and 1 more.",
    "Synthesized 3 subtopic(s), 8 claim(s), and 1 contradiction(s).",
    "Heuristic score=52.0/100, approved=False, refine=True.",
    "LLM unavailable for writing; assembled the report from the Analysis Agent's synthesis with 4 reference(s).",
    "Yetersiz. [Stopped refinement: retry or resource budget reached (1/1). Proceeding with available evidence.]",
    "Unreferenced bibliography entries present: [7].",
    "Invalid inline citation numbers with no bibliography entry: [9].",
    "References to unregistered source IDs: ['WEB-9'].",
    "gemini quota exhausted for model 'm'. It resets in 3h 2m. Options: wait for the reset, choose another model in "
    "Settings (quotas are counted per model), enable billing for the API key, or switch provider. Provider response: 429",
    "LLM fallback: gemini/a unavailable (ProviderRateLimitError); switched to groq/b.",
])
def test_code_messages_have_a_turkish_version(text) -> None:
    translated = translate_message(text, "tr")
    assert translated != text
    assert not ENGLISH.search(translated), translated
    assert translate_message(translated, "tr") == translated  # translating twice is harmless


def test_every_label_used_in_the_results_view_is_translated() -> None:
    missing = []
    for path in ("ui/components/results.py", "ui/components/agent_panel.py", "ui/components/charts.py", "ui/pages/results.py"):
        source = (ROOT / path).read_text(encoding="utf-8")
        for match in re.finditer(r"\b(?:tr|t)\(((?:\s*(?:\"[^\"]*\"|'[^']*'))+)", source):
            label = "".join(a or b for a, b in re.findall(r"\"([^\"]*)\"|'([^']*)'", match.group(1)))
            if label and label not in TURKISH:
                missing.append(f"{path}: {label}")
    assert missing == []


def test_standard_headings_are_translated_and_own_headings_kept() -> None:
    assert localize_heading("Research Methodology", "tr") == "Araştırma Yöntemi"
    assert localize_heading("1. Introduction", "tr") == "1. Giriş"
    assert localize_heading("Kuantum anahtar dağıtımı", "tr") == "Kuantum anahtar dağıtımı"


def test_exports_of_a_turkish_session_are_turkish(isolated_settings) -> None:
    _, snapshot = _turkish_run(isolated_settings)
    markdown = export_markdown(snapshot, isolated_settings)
    assert "## Yönetici Özeti" in markdown and "**Dil:** Türkçe" in markdown and "hızlı" in markdown
    assert "Executive Summary" not in markdown
    data = export_json(snapshot, isolated_settings)
    assert "alt konu" in data and "Planned " not in data
    assert export_pdf(snapshot, isolated_settings).startswith(b"%PDF")


class _ManyResults(BaseWebSearchClient):
    def search(self, query, max_results=5, search_depth="basic"):
        return [
            RawWebResult(title=f"{query} {i}", url=f"https://example.com/{query}/{i}", content=f"English text {i}",
                         score=0.9, source_type=SourceType.WEB)
            for i in range(max_results)
        ]


def test_sources_after_the_tenth_also_get_turkish_evidence() -> None:
    config = ResearchConfig(query="Katı hal pilleri", language=OutputLanguage.TURKISH, target_total_sources=15)
    llm = MockLLMProvider(auto_demo=True)
    result = WebResearchAgent(llm, _ManyResults()).run(config, queries=["a", "b", "c"], subtopics=["Maliyet"])
    assert len(result["extracted_evidence"]) == 15
    assert all("kanıt" in ev.excerpt for ev in result["extracted_evidence"])
    assert result["api_usage"]["llm_calls"] == 2


def test_academic_evidence_is_turkish() -> None:
    config = ResearchConfig(query="Katı hal pilleri", language=OutputLanguage.TURKISH)
    agent = AcademicResearchAgent(MockLLMProvider(auto_demo=True), MockAcademicSearchClient())
    result = agent.run(config, queries=["solid state battery"], subtopics=["Maliyet"])
    assert result["extracted_evidence"]
    assert all("bulgu" in ev.excerpt for ev in result["extracted_evidence"])

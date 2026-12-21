"""Optional live tests against real APIs.

Skipped by default. To run them (network access; Gemini/Tavily calls may cost money):

    $env:RUN_LIVE_TESTS = "1"; pytest -m live          # PowerShell
    RUN_LIVE_TESTS=1 pytest -m live                    # bash

Each test also skips when its API key is not configured.
"""

from __future__ import annotations

import os

import pytest

from config import get_settings
from models.research import ResearchPlan
from models.session import SessionStatus
from models.source import AccessLevel

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RUN_LIVE_TESTS") != "1", reason="Set RUN_LIVE_TESTS=1 to run live API tests."),
]


def _require(condition: bool, what: str) -> None:
    if not condition:
        pytest.skip(f"{what} is not configured.")


def test_gemini_returns_valid_structured_plan() -> None:
    settings = get_settings()
    _require(settings.has_provider_credentials("gemini"), "GOOGLE_API_KEY")
    from providers.provider_factory import create_llm_provider

    llm = create_llm_provider(settings=settings, provider="gemini")
    plan, response = llm.generate_structured(
        "Research Question: What limits grid-scale battery storage?\n"
        "Constraints: at most 3 subtopics, 2 web queries, 1 academic query.\n"
        "Generate a focused, non-redundant ResearchPlan.",
        ResearchPlan,
    )
    assert plan.subtopics and plan.web_search_queries
    assert response.total_tokens >= 0


def test_tavily_returns_real_sources() -> None:
    settings = get_settings()
    key = settings.get_secret_value("tavily_api_key")
    _require(key is not None, "TAVILY_API_KEY")
    from tools.web_search import TavilyWebSearchClient

    hits = TavilyWebSearchClient(api_key=key).search("solid-state battery commercialization", max_results=2)
    assert hits
    assert all(hit.url.startswith(("http://", "https://")) for hit in hits)


def test_arxiv_returns_abstract_level_publications() -> None:
    from tools.academic_search import ArxivSearchClient

    papers = ArxivSearchClient().search("retrieval augmented generation hallucination", max_results=2)
    assert papers
    assert all("arxiv.org" in p.paper_url for p in papers)
    assert all(p.access_level == AccessLevel.ABSTRACT for p in papers)


@pytest.mark.usefixtures("isolated_db")
def test_live_quick_research_end_to_end() -> None:
    settings = get_settings()
    _require(settings.has_provider_credentials("gemini"), "GOOGLE_API_KEY")
    _require(settings.get_secret_value("tavily_api_key") is not None, "TAVILY_API_KEY")
    from services.research_service import ResearchService, build_research_components, build_research_config

    components = build_research_components(settings, provider="gemini")
    config = build_research_config(settings, query="What limits grid-scale battery storage deployment?",
                                   depth="quick", llm_provider="gemini", llm_model=components.model_name)
    snapshot = ResearchService(components, settings=settings).run(config)

    assert snapshot.status == SessionStatus.COMPLETED
    assert snapshot.is_demo is False
    assert snapshot.total_sources > 0
    assert snapshot.report is not None and snapshot.report.citation_validation is not None

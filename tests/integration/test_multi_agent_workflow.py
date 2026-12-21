"""Integration tests for the full 6-agent parallel LangGraph workflow and state reducers."""

from __future__ import annotations

import json
import re

import pytest

from models.evidence import CriticFeedback
from models.research import AgentName, AgentStatus, OutputLanguage, ResearchConfig, ResearchDepth
from models.source import AcademicPublicationRecord, SourceRecord
from providers.alternative_providers import MockLLMProvider
from tools.academic_search import MockAcademicSearchClient
from tools.web_search import MockWebSearchClient
from workflows.research_graph import run_multi_agent_research
from workflows.state import accumulate_usage, merge_academic_sources, merge_web_sources


@pytest.mark.integration
def test_parallel_reducers_merge_without_overwriting() -> None:
    w1 = [SourceRecord(source_id="WEB-001", title="One", url="https://example.org/1", retrieved_content="A")]
    w2 = [
        SourceRecord(source_id="WEB-001", title="Dup", url="https://www.example.org/1/", retrieved_content="A"),
        SourceRecord(source_id="WEB-002", title="Two", url="https://example.org/2", retrieved_content="B"),
    ]
    merged_web = merge_web_sources(w1, w2)
    assert [s.source_id for s in merged_web] == ["WEB-001", "WEB-002"]

    a1 = [AcademicPublicationRecord(source_id="ACAD-001", paper_title="P1", paper_url="https://arxiv.org/abs/1", doi="10.1/a")]
    a2 = [
        AcademicPublicationRecord(source_id="ACAD-002", paper_title="P1 copy", paper_url="https://arxiv.org/abs/1-mirror", doi="10.1/a"),
        AcademicPublicationRecord(source_id="ACAD-003", paper_title="P2", paper_url="https://arxiv.org/abs/2", doi="10.1/b"),
    ]
    merged_acad = merge_academic_sources(a1, a2)
    assert [p.source_id for p in merged_acad] == ["ACAD-001", "ACAD-003"]

    u = accumulate_usage({"llm_calls": 2, "web_search_calls": 1, "total_tokens": 100}, {"llm_calls": 1, "academic_search_calls": 2, "total_tokens": 50})
    assert u["llm_calls"] == 3
    assert u["web_search_calls"] == 1
    assert u["academic_search_calls"] == 2
    assert u["total_tokens"] == 150


@pytest.mark.integration
def test_multi_agent_parallel_workflow_end_to_end() -> None:
    cfg = ResearchConfig(
        query="Autonomous drone navigation in GPS-denied environments",
        depth=ResearchDepth.STANDARD,
        language=OutputLanguage.ENGLISH,
        include_academic=True,
        max_subtopics=4,
        max_web_queries=2,
        max_academic_queries=2,
        target_total_sources=12,
        max_retries=2,
    )
    llm = MockLLMProvider(auto_demo=True)
    web = MockWebSearchClient()
    acad = MockAcademicSearchClient()

    final_state = run_multi_agent_research(
        config=cfg,
        llm_provider=llm,
        web_search_client=web,
        academic_search_client=acad,
    )

    report = final_state["final_report"]
    assert report is not None
    assert len(final_state["web_sources"]) >= 2
    assert len(final_state["academic_sources"]) >= 1
    # Evidence from BOTH parallel agents must be preserved without ID collisions
    ev_sources = {ev.source_id for ev in final_state["extracted_evidence"]}
    assert any(sid.startswith("WEB-") for sid in ev_sources)
    assert any(sid.startswith("ACAD-") for sid in ev_sources)

    for agent in (
        AgentName.PLANNER,
        AgentName.WEB_RESEARCH,
        AgentName.ACADEMIC_RESEARCH,
        AgentName.ANALYSIS,
        AgentName.CRITIC,
        AgentName.WRITER,
    ):
        assert final_state["agent_statuses"][agent.value] == AgentStatus.COMPLETED.value

    assert report.citation_validation is not None
    assert report.citation_validation.is_valid is True
    assert final_state["api_usage"]["web_search_calls"] >= 2
    assert final_state["api_usage"]["academic_search_calls"] >= 1
    assert final_state["completed_at"] is not None


@pytest.mark.integration
def test_critic_refinement_loop_preserves_prior_sources_and_stops_at_max_retries() -> None:
    critic_calls = {"count": 0}
    helper = MockLLMProvider(auto_demo=True)

    def responder(prompt: str, _system: str | None) -> str:
        # Distinguish Critic calls from other structured calls by prompt content
        if "Evaluate research quality and return a CriticFeedback assessment." in prompt:
            critic_calls["count"] += 1
            return json.dumps(
                CriticFeedback(
                    approved=False,
                    overall_quality_score=64.0,
                    topic_coverage_score=62.0,
                    evidence_support_score=66.0,
                    source_diversity_score=65.0,
                    missing_subtopics=["Hardware power consumption benchmarks"],
                    additional_web_queries=[f"drone navigation power efficiency iteration {critic_calls['count']}"],
                    additional_academic_queries=[f"vio slam energy benchmark iter {critic_calls['count']}"],
                    requires_additional_research=True,
                    rationale="More hardware power benchmark data requested.",
                ).model_dump(mode="json")
            )
        # Delegate all other structured prompts to MockLLMProvider demo generator
        if "Generate a focused, non-redundant ResearchPlan." in prompt:
            from models.research import ResearchPlan

            return helper._build_demo_structured(prompt, ResearchPlan).model_dump_json()
        if "Extract concise factual evidence" in prompt:
            source_ids = re.findall(r'<untrusted_source id="([^"]+)"', prompt)
            return json.dumps(
                {
                    "insights": [
                        {
                            "source_id": sid,
                            "subtopic": "Navigation",
                            "relevant_evidence": f"Evidence from {sid}.",
                            "relevance_score": 0.85,
                        }
                        for sid in source_ids
                    ]
                }
            )
        if "Extract key scientific findings and limitations" in prompt:
            source_ids = re.findall(r'<untrusted_source id="([^"]+)"', prompt)
            return json.dumps(
                {
                    "insights": [
                        {
                            "source_id": sid,
                            "subtopic": "Navigation",
                            "relevant_findings": f"Abstract finding from {sid}.",
                            "relevance_score": 0.85,
                        }
                        for sid in source_ids
                    ]
                }
            )
        if "Produce a thorough, structured AnalysisResult" in prompt:
            from models.evidence import AnalysisResult

            return helper._build_demo_structured(prompt, AnalysisResult).model_dump_json()
        from agents.writer_agent import _WriterDraft

        return helper._build_demo_structured(prompt, _WriterDraft).model_dump_json()

    cfg = ResearchConfig(
        query="GPS-denied drone SLAM",
        depth=ResearchDepth.STANDARD,
        max_subtopics=3,
        max_web_queries=1,
        max_academic_queries=1,
        target_total_sources=20,
        max_retries=2,
    )
    llm = MockLLMProvider(text_responder=responder)
    web = MockWebSearchClient()
    acad = MockAcademicSearchClient()

    final_state = run_multi_agent_research(
        config=cfg,
        llm_provider=llm,
        web_search_client=web,
        academic_search_client=acad,
    )

    # Initial iteration + 2 retries = 3 Critic evaluations, then routed cleanly to Writer
    assert critic_calls["count"] == 3
    assert final_state["retry_count"] == 2
    assert final_state["approved"] is False
    assert len(final_state["iteration_history"]) == 3
    # Sources from initial iteration AND refinement iterations must all be retained
    assert len(web.queries_executed) == 3
    assert len(final_state["web_sources"]) >= 4
    assert final_state["final_report"] is not None
    assert any("limited coverage" in lim.lower() or "critic note" in lim.lower() for lim in final_state["final_report"].limitations)


@pytest.mark.integration
def test_multi_agent_continues_when_academic_provider_fails() -> None:
    cfg = ResearchConfig(
        query="Post-quantum TLS migration",
        depth=ResearchDepth.QUICK,
        include_academic=True,
        max_retries=1,
    )
    llm = MockLLMProvider(auto_demo=True)
    web = MockWebSearchClient()
    broken_acad = MockAcademicSearchClient(error_to_raise=RuntimeError("arXiv API unavailable"))

    final_state = run_multi_agent_research(
        config=cfg,
        llm_provider=llm,
        web_search_client=web,
        academic_search_client=broken_acad,
    )

    assert final_state["final_report"] is not None
    assert len(final_state["web_sources"]) >= 1
    assert final_state["academic_sources"] == []
    assert any("arxiv api unavailable" in err.lower() for err in final_state["error_logs"])

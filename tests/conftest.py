"""Shared pytest fixtures for Searchentic test suites."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from typing import Any

import pytest

from agents.writer_agent import WriterAgent
from config import Settings
from database.database import configure_database, dispose_engine
from models.evidence import AnalysisResult, ClaimCategory, ClaimRecord, CriticFeedback, EvidenceRecord
from models.report import ReportSection, ResearchReport
from models.research import (
    AgentExecutionRecord,
    AgentName,
    AgentStatus,
    ApiUsageStats,
    OutputLanguage,
    ResearchDepth,
    ResearchPlan,
)
from models.session import IterationRecord, ResearchSnapshot, SessionStatus
from models.source import AcademicPublicationRecord, SourceRecord, SourceType
from providers.alternative_providers import MockLLMProvider
from tools.citation_validator import CitationValidator
from tools.source_registry import SourceRegistry


@pytest.fixture
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path) -> Settings:
    """Create isolated Settings without reading user secrets from host environment."""
    for env_var in (
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "GROQ_API_KEY",
        "TAVILY_API_KEY",
        "LLM_PROVIDER",
        "LLM_MODEL",
    ):
        monkeypatch.delenv(env_var, raising=False)

    return Settings(
        _env_file=None,
        llm_provider="mock",
        llm_model="mock-research-model",
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        reports_dir=tmp_path / "reports",
    )


@pytest.fixture
def isolated_db(tmp_path) -> Iterator[str]:
    """Point the database layer at a fresh SQLite file for one test."""
    url = f"sqlite:///{(tmp_path / 'researchai_test.db').as_posix()}"
    configure_database(url)
    yield url
    dispose_engine()


@pytest.fixture
def sample_research_plan() -> ResearchPlan:
    """Provide a valid ResearchPlan fixture."""
    return ResearchPlan(
        research_topic="Solid-State Battery Commercialization",
        research_objective="Evaluate technical readiness, manufacturing barriers, and market timeline.",
        subtopics=[
            "Electrolyte materials",
            "Manufacturing scalability",
            "Safety and cycle life",
        ],
        web_search_queries=[
            "solid state battery commercialization timeline 2025",
            "solid state battery manufacturing cost challenges",
        ],
        academic_search_queries=[
            "solid state electrolyte dendrite suppression review",
        ],
        research_priorities=["Manufacturing cost", "Cycle stability"],
    )


@pytest.fixture
def mock_llm_provider(sample_research_plan: ResearchPlan) -> MockLLMProvider:
    """Provide a deterministic MockLLMProvider with pre-registered structured outputs."""
    return MockLLMProvider(
        structured_responses={ResearchPlan: sample_research_plan},
    )


def _critic(score: float, approved: bool, refine: bool) -> CriticFeedback:
    return CriticFeedback(
        approved=approved,
        overall_quality_score=score,
        topic_coverage_score=score + 2,
        evidence_support_score=score - 1,
        source_diversity_score=score - 3,
        missing_subtopics=[] if approved else ["Recycling economics"],
        additional_web_queries=["solid state battery recycling cost"] if refine else [],
        requires_additional_research=refine,
        rationale="Heuristic assessment for tests.",
    )


def build_sample_snapshot(
    research_id: str = "RES-TEST-001",
    *,
    language: OutputLanguage = OutputLanguage.ENGLISH,
    is_demo: bool = False,
    status: SessionStatus = SessionStatus.COMPLETED,
    with_report: bool = True,
    **overrides: Any,
) -> ResearchSnapshot:
    """Build a fully populated, internally consistent ResearchSnapshot."""
    web = [
        SourceRecord(
            source_id="WEB-001",
            title="Solid-state battery outlook 2025",
            url="https://www.example.org/ssb-outlook/",
            author="Jane Doe",
            published_date="2025-03-01",
            retrieved_content="Industry outlook describing pilot production lines.",
            relevant_evidence="Pilot lines target 2027 for limited production.",
            relevance_score=0.92,
            source_type=SourceType.NEWS,
        ),
        SourceRecord(
            source_id="WEB-002",
            title="Manufacturing cost analysis",
            url="https://energy.example.gov/reports/ssb-costs?year=2025",
            retrieved_content="Government cost analysis of electrolyte processing.",
            relevant_evidence="Dry-room processing raises cost per kWh.",
            relevance_score=0.81,
            source_type=SourceType.GOVERNMENT,
        ),
    ]
    academic = [
        AcademicPublicationRecord(
            source_id="ACAD-001",
            paper_title="Dendrite suppression in sulfide solid electrolytes",
            authors=["Ayşe Kaya", "Burak Demir"],
            publication_year=2024,
            abstract="We study dendrite growth in sulfide electrolytes under high current density.",
            doi="https://doi.org/10.48550/ARXIV.2401.00001",
            paper_url="https://arxiv.org/abs/2401.00001",
            pdf_url="https://arxiv.org/pdf/2401.00001",
            relevant_findings="Interlayers reduced dendrite penetration in lab cells.",
            provider="arxiv",
            is_preprint=True,
            relevance_score=0.88,
        )
    ]
    evidence = [
        EvidenceRecord(
            evidence_id="EV-WEB-001-01",
            source_id="WEB-001",
            subtopic="Manufacturing scalability",
            excerpt="Pilot lines target 2027 for limited production.",
            confidence=0.8,
        ),
        EvidenceRecord(
            evidence_id="EV-ACAD-001-01",
            source_id="ACAD-001",
            subtopic="Safety and cycle life",
            excerpt="Interlayers reduced dendrite penetration in lab cells.",
            relevance_note="Abstract-level evidence only.",
            confidence=0.7,
        ),
    ]
    analysis = AnalysisResult(
        overall_synthesis="Evidence points to gradual commercialization constrained by cost.",
        common_findings=["Manufacturing cost is the main barrier."],
        claims=[
            ClaimRecord(
                claim_text="Pilot production targets 2027.",
                subtopic="Manufacturing scalability",
                category=ClaimCategory.DIRECTLY_SUPPORTED,
                supporting_source_ids=["WEB-001"],
            )
        ],
    )

    report: ResearchReport | None = None
    if with_report:
        registry = SourceRegistry.from_records(web, academic, evidence)
        bibliography = registry.to_bibliography()
        is_tr = language == OutputLanguage.TURKISH
        title = "Katı Hal Bataryaları: Güncel Durum" if is_tr else "Solid-State Batteries: Current Status"
        summary = (
            "Üretim maliyeti en büyük engeldir [2]. İşlemci ğüşçöİĞÜŞÇÖ."
            if is_tr
            else "Commercialization is expected gradually; cost remains the main barrier [1][2]."
        )
        sections = [
            ReportSection(heading="Introduction", content="Solid-state batteries promise higher safety [1]."),
            ReportSection(
                heading="Key Findings",
                content="- Pilot lines target **2027** [1].\n- Dendrite suppression improved in lab cells [3].",
                cited_source_ids=["WEB-001", "ACAD-001"],
            ),
            ReportSection(heading="Detailed Analysis", content="Costs are driven by dry-room processing [2]."),
        ]
        limitations = ["Academic evidence is abstract-level only."]
        markdown = WriterAgent._format_markdown(
            title=title,
            executive_summary=summary,
            sections=sections,
            limitations=limitations,
            bibliography=bibliography,
            language=language,
        )
        report = ResearchReport(
            research_id=research_id,
            title=title,
            executive_summary=summary,
            sections=sections,
            key_findings=["Cost is the dominant barrier [2]."],
            contradictory_findings=["Timelines differ between industry and government sources."],
            limitations=limitations,
            bibliography=bibliography,
            markdown_content=markdown,
            language=language,
            generated_at=datetime(2026, 11, 25, 12, 0, tzinfo=timezone.utc),
        )
        report = report.model_copy(
            update={
                "citation_validation": CitationValidator().validate_report(
                    report=report, registry=registry, evidence_records=evidence, claims=analysis.claims
                )
            }
        )

    started = datetime(2026, 11, 25, 11, 59, tzinfo=timezone.utc)
    executions = [
        AgentExecutionRecord(
            agent_name=name,
            iteration=iteration,
            status=AgentStatus.COMPLETED,
            current_task=f"{name.value} task",
            duration_seconds=duration,
            sources_collected=sources,
            tokens_used=100,
            output_summary=f"{name.value} done",
            started_at=started,
            completed_at=started,
        )
        for name, iteration, duration, sources in (
            (AgentName.PLANNER, 1, 0.5, 0),
            (AgentName.WEB_RESEARCH, 1, 1.5, 2),
            (AgentName.ACADEMIC_RESEARCH, 1, 1.2, 1),
            (AgentName.ANALYSIS, 1, 0.8, 0),
            (AgentName.CRITIC, 1, 0.4, 0),
            (AgentName.CRITIC, 2, 0.3, 0),
            (AgentName.WRITER, 2, 0.9, 3),
        )
    ]
    data: dict[str, Any] = {
        "research_id": research_id,
        "query": "What limits solid-state battery commercialization?",
        "objective": "Assess barriers and timeline.",
        "depth": ResearchDepth.STANDARD,
        "language": language,
        "status": status,
        "llm_provider": "mock",
        "model_name": "mock-research-model",
        "is_demo": is_demo,
        "config": {"query": "What limits solid-state battery commercialization?", "max_retries": 2},
        "plan": ResearchPlan(
            research_topic="Solid-state batteries",
            research_objective="Assess barriers and timeline.",
            subtopics=["Manufacturing scalability", "Safety and cycle life"],
            web_search_queries=["solid state battery cost"],
        ),
        "web_sources": web,
        "academic_sources": academic,
        "evidence": evidence,
        "analysis": analysis,
        "iterations": [
            IterationRecord(
                iteration=1, overall_quality_score=60, topic_coverage_score=62,
                evidence_support_score=59, source_diversity_score=57,
                approved=False, requires_additional_research=True, feedback=_critic(60, False, True),
            ),
            IterationRecord(
                iteration=2, overall_quality_score=78, topic_coverage_score=80,
                evidence_support_score=77, source_diversity_score=75,
                approved=True, requires_additional_research=False, feedback=_critic(78, True, False),
            ),
        ],
        "quality_assessment": {"overall_quality_score": 78, "is_heuristic": True},
        "agent_executions": executions,
        "api_usage": ApiUsageStats(
            llm_calls=7, web_search_calls=2, academic_search_calls=1,
            prompt_tokens=1000, completion_tokens=500, total_tokens=1500,
        ),
        "error_logs": [],
        "report": report,
        "retry_count": 1,
        "total_duration_sec": 5.6,
        "created_at": started,
        "completed_at": datetime(2026, 11, 25, 12, 0, 6, tzinfo=timezone.utc),
    }
    data.update(overrides)
    return ResearchSnapshot(**data)


@pytest.fixture
def snapshot_factory() -> Callable[..., ResearchSnapshot]:
    """Return the sample snapshot builder so tests can create variants."""
    return build_sample_snapshot

"""Integration tests: ResearchService -> LangGraph -> SQLite -> history -> exports."""

from __future__ import annotations

import io
from typing import Any

import pytest
from langgraph.graph import END, START, StateGraph
from pypdf import PdfReader

from config import Settings
from database.repositories import ResearchRepository
from models.evidence import CriticFeedback
from models.research import AgentName
from models.session import SessionStatus
from providers.alternative_providers import MockLLMProvider
from services.export_service import ExportFormat, ExportService
from services.metrics_service import MetricsService
from services.report_service import ReportService
from services.research_service import (
    ResearchComponents,
    ResearchService,
    WorkflowEventType,
    build_research_components,
    build_research_config,
)
from tools.academic_search import MockAcademicSearchClient
from tools.web_search import MockWebSearchClient
from workflows.state import ResearchState

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("isolated_db")]


@pytest.fixture
def settings(isolated_settings: Settings) -> Settings:
    return isolated_settings


class RefiningMockLLM(MockLLMProvider):
    """Mock LLM whose first Critic call requests one round of additional research."""

    def __init__(self) -> None:
        super().__init__(auto_demo=True)
        self.critic_calls = 0

    def generate_structured(self, prompt: str, schema: type, system_prompt: str | None = None):
        result, response = super().generate_structured(prompt, schema, system_prompt)
        if schema is CriticFeedback:
            self.critic_calls += 1
            if self.critic_calls == 1:
                result = CriticFeedback(
                    approved=False,
                    overall_quality_score=55,
                    topic_coverage_score=50,
                    evidence_support_score=58,
                    source_diversity_score=52,
                    missing_subtopics=["Recycling economics"],
                    additional_web_queries=["solid state battery recycling economics"],
                    requires_additional_research=True,
                    rationale="Coverage gap on recycling.",
                )
        return result, response


def _components(llm: MockLLMProvider | None = None) -> ResearchComponents:
    return ResearchComponents(
        llm_provider=llm or MockLLMProvider(auto_demo=True),
        web_search_client=MockWebSearchClient(),
        academic_search_client=MockAcademicSearchClient(),
        uses_mock_llm=True,
        uses_mock_search=True,
    )


def test_research_run_streams_real_events_persists_and_exports(settings: Settings, tmp_path) -> None:
    components = build_research_components(settings, provider="mock")
    config = build_research_config(
        settings, query="Solid-state battery manufacturing bottlenecks", depth="quick",
        llm_provider="mock", llm_model=components.model_name,
    )
    events: list[Any] = []

    snapshot = ResearchService(components, settings=settings).run(config, on_event=events.append)

    assert snapshot.status == SessionStatus.COMPLETED
    assert snapshot.is_demo is True
    assert snapshot.report is not None and snapshot.total_sources >= 2
    assert snapshot.error_logs == []

    # Event stream comes from the real LangGraph task lifecycle
    order = [(e.type, e.node) for e in events]
    assert order[0] == (WorkflowEventType.NODE_STARTED, "planner")
    assert order[-1][0] == WorkflowEventType.WORKFLOW_COMPLETED
    analysis_start = order.index((WorkflowEventType.NODE_STARTED, "analysis"))
    assert order.index((WorkflowEventType.NODE_STARTED, "web_research")) < analysis_start
    assert order.index((WorkflowEventType.NODE_STARTED, "academic_research")) < analysis_start
    completed = {e.agent for e in events if e.type == WorkflowEventType.NODE_COMPLETED}
    assert {AgentName.PLANNER, AgentName.WEB_RESEARCH, AgentName.ACADEMIC_RESEARCH,
            AgentName.ANALYSIS, AgentName.CRITIC, AgentName.WRITER} <= completed

    # The stored session is identical to the returned snapshot
    history = ReportService(reports_dir=tmp_path)
    stored = history.get_snapshot(config.research_id)
    assert stored is not None
    assert stored.model_dump(mode="json") == snapshot.model_dump(mode="json")
    assert [s.research_id for s in history.list_history()] == [config.research_id]
    assert history.validate_citations(stored).is_valid is True

    analytics = MetricsService().get_analytics()
    assert analytics.total_sessions == 1 and analytics.completed_sessions == 1

    exporter = ExportService(output_dir=tmp_path / "exports", settings=settings)
    for fmt in ExportFormat:
        assert exporter.save(stored, fmt).exists()
    pdf = PdfReader(io.BytesIO(exporter.render(stored, ExportFormat.PDF)))
    assert "DEMONSTRATION MODE" in pdf.pages[0].extract_text()


def test_refinement_iterations_are_persisted(settings: Settings) -> None:
    llm = RefiningMockLLM()
    config = build_research_config(
        settings, query="Solid-state battery recycling", depth="standard",
        llm_provider="mock", llm_model=llm.model_name,
    )
    snapshot = ResearchService(_components(llm), settings=settings).run(config)

    assert llm.critic_calls == 2
    assert snapshot.retry_count == 1
    assert [it.iteration for it in snapshot.iterations] == [1, 2]
    assert snapshot.iterations[0].requires_additional_research is True
    stored = ReportService().get_snapshot(config.research_id)
    assert stored is not None
    assert [it.overall_quality_score for it in stored.iterations][0] == 55
    assert {rec.iteration for rec in stored.agent_executions if rec.agent_name == AgentName.WEB_RESEARCH} == {1, 2}


def test_workflow_crash_is_persisted_as_failed(settings: Settings) -> None:
    def broken_graph(*_clients: Any):
        def explode(_state: ResearchState) -> dict[str, Any]:
            raise RuntimeError("simulated node crash")

        builder = StateGraph(ResearchState)
        builder.add_node("planner", explode)
        builder.add_edge(START, "planner")
        builder.add_edge("planner", END)
        return builder.compile()

    config = build_research_config(settings, query="Crash test query", depth="quick", llm_provider="mock")
    events: list[Any] = []
    snapshot = ResearchService(_components(), settings=settings, graph_builder=broken_graph).run(
        config, on_event=events.append
    )

    assert snapshot.status == SessionStatus.FAILED
    assert any("simulated node crash" in err for err in snapshot.error_logs)
    assert events[-1].type == WorkflowEventType.WORKFLOW_FAILED
    stored = ReportService().get_snapshot(config.research_id)
    assert stored is not None and stored.status == SessionStatus.FAILED
    assert stored.completed_at is not None


def test_persistence_failure_is_reported_not_swallowed(settings: Settings, monkeypatch) -> None:
    def failing_save(self, snapshot):  # noqa: ANN001
        raise RuntimeError("disk full")

    monkeypatch.setattr(ResearchRepository, "save_snapshot", failing_save)
    config = build_research_config(settings, query="Persistence failure query", depth="quick", llm_provider="mock")
    snapshot = ResearchService(_components(), settings=settings).run(config)

    assert snapshot.status == SessionStatus.COMPLETED
    assert snapshot.report is not None
    assert any("Persistence error" in err and "disk full" in err for err in snapshot.error_logs)


def test_event_callback_errors_do_not_abort_research(settings: Settings) -> None:
    def broken_ui(_event: Any) -> None:
        raise ValueError("widget crashed")

    config = build_research_config(settings, query="Callback robustness", depth="quick", llm_provider="mock")
    snapshot = ResearchService(_components(), settings=settings).run(config, on_event=broken_ui)
    assert snapshot.status == SessionStatus.COMPLETED


def test_research_config_uses_mode_profiles(settings: Settings) -> None:
    quick = build_research_config(settings, query="Mode profile test", depth="quick", llm_provider="mock")
    deep = build_research_config(settings, query="Mode profile test", depth="deep", llm_provider="mock", max_retries=1)
    assert (quick.max_subtopics, quick.max_web_queries, quick.max_academic_queries) == (3, 3, 1)
    assert (quick.target_total_sources, quick.max_retries) == (5, 1)
    assert (deep.max_subtopics, deep.target_total_sources) == (8, 25)
    assert deep.max_retries == 1  # explicit override wins


class PlannerDownLLM(MockLLMProvider):
    """Mock LLM that fails like a retired/unauthorized model on the Planner call."""

    def __init__(self) -> None:
        super().__init__(auto_demo=True)
        self.calls = 0

    def generate_structured(self, prompt, schema, system_prompt=None):
        self.calls += 1
        from providers.llm_provider import ProviderConfigurationError

        raise ProviderConfigurationError("gemini rejected the request for model 'x'. Check LLM_MODEL ...")


def test_failed_planner_stops_the_run_and_marks_it_failed(settings: Settings) -> None:
    llm = PlannerDownLLM()
    config = build_research_config(settings, query="Planner failure test", depth="quick", llm_provider="mock")
    snapshot = ResearchService(_components(llm), settings=settings).run(config)

    assert snapshot.status == SessionStatus.FAILED
    assert snapshot.report is None
    assert llm.calls == 1  # no Critic/Writer calls after the Planner failed
    assert [r.agent_name for r in snapshot.agent_executions] == [AgentName.PLANNER]
    assert any("PlannerAgent error" in e and "LLM_MODEL" in e for e in snapshot.error_logs)
    assert snapshot.api_usage.web_search_calls == 0


def test_critic_refinement_adds_sources_after_target_is_reached(settings: Settings) -> None:
    """Quick mode: the first pass reaches the source target; a refinement must still add sources."""
    llm = RefiningMockLLM()
    config = build_research_config(settings, query="Grid-scale battery storage barriers", depth="quick",
                                   llm_provider="mock", llm_model=llm.model_name)
    snapshot = ResearchService(_components(llm), settings=settings).run(config)

    first_pass = [r for r in snapshot.agent_executions if r.agent_name == AgentName.WEB_RESEARCH and r.iteration == 1]
    refinement = [r for r in snapshot.agent_executions if r.agent_name == AgentName.WEB_RESEARCH and r.iteration == 2]
    assert llm.critic_calls == 2 and snapshot.retry_count == 1
    assert first_pass and refinement
    assert snapshot.total_sources > config.target_total_sources  # refinement could add evidence
    assert snapshot.total_sources <= config.source_cap
    assert refinement[0].sources_collected > 0

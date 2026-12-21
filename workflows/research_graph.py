"""LangGraph workflow orchestration for Searchentic (MVP and full 6-agent parallel graph)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agents.academic_agent import AcademicResearchAgent
from agents.analysis_agent import AnalysisAgent
from agents.critic_agent import CriticAgent
from agents.planner_agent import PlannerAgent
from agents.web_research_agent import WebResearchAgent
from agents.writer_agent import WriterAgent
from models.research import AgentExecutionRecord, ResearchConfig
from providers.llm_provider import BaseLLMProvider
from tools.academic_search import BaseAcademicSearchClient
from tools.web_search import BaseWebSearchClient
from workflows.routing import route_after_critic, route_after_mvp_planner, route_after_planner, route_from_start
from workflows.state import ResearchState, create_initial_state


def _telemetry_maps(executions: list[AgentExecutionRecord]) -> tuple[dict[str, str], dict[str, float]]:
    statuses: dict[str, str] = {}
    times: dict[str, float] = {}
    for rec in executions:
        statuses[rec.agent_name.value] = rec.status.value
        times[rec.agent_name.value] = rec.duration_seconds
    return statuses, times


def build_mvp_research_graph(
    llm_provider: BaseLLMProvider,
    web_search_client: BaseWebSearchClient,
) -> CompiledStateGraph:
    """Build the Phase 2 MVP graph: Planner -> WebResearch -> Writer."""
    planner = PlannerAgent(llm_provider=llm_provider)
    web_researcher = WebResearchAgent(llm_provider=llm_provider, search_client=web_search_client)
    writer = WriterAgent(llm_provider=llm_provider)

    def planner_node(state: ResearchState) -> dict[str, Any]:
        result = planner.run(config=state["config"], iteration=state.get("iteration", 1))
        statuses, times = _telemetry_maps(result.get("agent_executions", []))
        result["agent_statuses"] = statuses
        result["agent_execution_times"] = times
        return result

    def web_research_node(state: ResearchState) -> dict[str, Any]:
        usage = state.get("api_usage", {})
        current_calls = (
            int(usage.get("llm_calls", 0))
            + int(usage.get("web_search_calls", 0))
            + int(usage.get("academic_search_calls", 0))
        )
        result = web_researcher.run(
            config=state["config"],
            queries=state.get("web_search_queries", []),
            subtopics=state.get("subtopics", []),
            existing_web_sources=state.get("web_sources", []),
            iteration=state.get("iteration", 1),
            current_api_calls=current_calls,
        )
        statuses, times = _telemetry_maps(result.get("agent_executions", []))
        result["agent_statuses"] = statuses
        result["agent_execution_times"] = times
        return result

    def writer_node(state: ResearchState) -> dict[str, Any]:
        result = writer.run(
            config=state["config"],
            plan=state.get("research_plan"),
            web_sources=state.get("web_sources", []),
            academic_sources=state.get("academic_sources", []),
            evidence=state.get("extracted_evidence", []),
            analysis=state.get("analysis_result"),
            critic_feedback=state.get("critic_feedback"),
            iteration=state.get("iteration", 1),
        )
        statuses, times = _telemetry_maps(result.get("agent_executions", []))
        result["agent_statuses"] = statuses
        result["agent_execution_times"] = times
        result["completed_at"] = datetime.now(timezone.utc)
        return result

    builder = StateGraph(ResearchState)
    builder.add_node("planner", planner_node)
    builder.add_node("web_research", web_research_node)
    builder.add_node("writer", writer_node)

    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", route_after_mvp_planner, ["web_research", END])
    builder.add_edge("web_research", "writer")
    builder.add_edge("writer", END)

    return builder.compile()


def build_multi_agent_research_graph(
    llm_provider: BaseLLMProvider,
    web_search_client: BaseWebSearchClient,
    academic_search_client: BaseAcademicSearchClient,
) -> CompiledStateGraph:
    """Build the complete 6-agent LangGraph workflow with parallel search and Critic refinement."""
    planner = PlannerAgent(llm_provider=llm_provider)
    web_researcher = WebResearchAgent(llm_provider=llm_provider, search_client=web_search_client)
    academic_researcher = AcademicResearchAgent(
        llm_provider=llm_provider, academic_client=academic_search_client
    )
    analyst = AnalysisAgent(llm_provider=llm_provider)
    critic = CriticAgent(llm_provider=llm_provider)
    writer = WriterAgent(llm_provider=llm_provider)

    def _current_api_calls(state: ResearchState) -> int:
        usage = state.get("api_usage", {})
        return (
            int(usage.get("llm_calls", 0))
            + int(usage.get("web_search_calls", 0))
            + int(usage.get("academic_search_calls", 0))
        )

    def planner_node(state: ResearchState) -> dict[str, Any]:
        result = planner.run(config=state["config"], iteration=state.get("iteration", 1))
        statuses, times = _telemetry_maps(result.get("agent_executions", []))
        result["agent_statuses"] = statuses
        result["agent_execution_times"] = times
        return result

    def web_research_node(state: ResearchState) -> dict[str, Any]:
        result = web_researcher.run(
            config=state["config"],
            queries=state.get("web_search_queries", []),
            subtopics=state.get("subtopics", []),
            existing_web_sources=state.get("web_sources", []),
            iteration=state.get("iteration", 1),
            current_api_calls=_current_api_calls(state),
        )
        statuses, times = _telemetry_maps(result.get("agent_executions", []))
        result["agent_statuses"] = statuses
        result["agent_execution_times"] = times
        return result

    def academic_research_node(state: ResearchState) -> dict[str, Any]:
        result = academic_researcher.run(
            config=state["config"],
            queries=state.get("academic_search_queries", []),
            subtopics=state.get("subtopics", []),
            existing_academic_sources=state.get("academic_sources", []),
            iteration=state.get("iteration", 1),
            current_api_calls=_current_api_calls(state),
        )
        statuses, times = _telemetry_maps(result.get("agent_executions", []))
        result["agent_statuses"] = statuses
        result["agent_execution_times"] = times
        return result

    def analysis_node(state: ResearchState) -> dict[str, Any]:
        result = analyst.run(
            config=state["config"],
            subtopics=state.get("subtopics", []),
            web_sources=state.get("web_sources", []),
            academic_sources=state.get("academic_sources", []),
            evidence=state.get("extracted_evidence", []),
            iteration=state.get("iteration", 1),
        )
        statuses, times = _telemetry_maps(result.get("agent_executions", []))
        result["agent_statuses"] = statuses
        result["agent_execution_times"] = times
        return result

    def critic_node(state: ResearchState) -> dict[str, Any]:
        usage = state.get("api_usage", {})
        current_iteration = state.get("iteration", 1)
        result = critic.run(
            config=state["config"],
            subtopics=state.get("subtopics", []),
            web_sources=state.get("web_sources", []),
            academic_sources=state.get("academic_sources", []),
            evidence=state.get("extracted_evidence", []),
            analysis=state.get("analysis_result"),
            retry_count=state.get("retry_count", 0),
            iteration=current_iteration,
            current_api_calls=_current_api_calls(state),
            current_total_tokens=int(usage.get("total_tokens", 0)),
        )
        statuses, times = _telemetry_maps(result.get("agent_executions", []))
        result["agent_statuses"] = statuses
        result["agent_execution_times"] = times
        if result.get("critic_feedback") is not None:
            fb = result["critic_feedback"]
            result["iteration_history"] = [
                {
                    "iteration": current_iteration,
                    "overall_quality_score": fb.overall_quality_score,
                    "topic_coverage_score": fb.topic_coverage_score,
                    "evidence_support_score": fb.evidence_support_score,
                    "source_diversity_score": fb.source_diversity_score,
                    "approved": fb.approved,
                    "requires_additional_research": fb.requires_additional_research,
                    "feedback": fb.model_dump(mode="json"),
                }
            ]
        return result

    def refine_dispatch_node(_state: ResearchState) -> dict[str, Any]:
        """Fan-out bridge node dispatching follow-up web and academic queries concurrently."""
        return {}

    def writer_node(state: ResearchState) -> dict[str, Any]:
        result = writer.run(
            config=state["config"],
            plan=state.get("research_plan"),
            web_sources=state.get("web_sources", []),
            academic_sources=state.get("academic_sources", []),
            evidence=state.get("extracted_evidence", []),
            analysis=state.get("analysis_result"),
            critic_feedback=state.get("critic_feedback"),
            iteration=state.get("iteration", 1),
        )
        statuses, times = _telemetry_maps(result.get("agent_executions", []))
        result["agent_statuses"] = statuses
        result["agent_execution_times"] = times
        result["completed_at"] = datetime.now(timezone.utc)
        return result

    builder = StateGraph(ResearchState)
    builder.add_node("planner", planner_node)
    builder.add_node("web_research", web_research_node)
    builder.add_node("academic_research", academic_research_node)
    builder.add_node("analysis", analysis_node)
    builder.add_node("critic", critic_node)
    builder.add_node("refine_dispatch", refine_dispatch_node)
    builder.add_node("writer", writer_node)

    builder.add_conditional_edges(
        START,
        route_from_start,
        ["planner", "web_research", "academic_research", "analysis", "critic", "writer"],
    )
    # Concurrent fan-out to Web and Academic research (or stop if planning failed)
    builder.add_conditional_edges("planner", route_after_planner, ["web_research", "academic_research", END])
    # Fan-in to Analysis
    builder.add_edge("web_research", "analysis")
    builder.add_edge("academic_research", "analysis")
    builder.add_edge("analysis", "critic")

    builder.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "refine": "refine_dispatch",
            "writer": "writer",
        },
    )
    builder.add_edge("refine_dispatch", "web_research")
    builder.add_edge("refine_dispatch", "academic_research")
    builder.add_edge("writer", END)

    return builder.compile()


def run_mvp_research(
    config: ResearchConfig,
    llm_provider: BaseLLMProvider,
    web_search_client: BaseWebSearchClient,
) -> ResearchState:
    """Execute the Phase 2 MVP research workflow synchronously."""
    graph = build_mvp_research_graph(
        llm_provider=llm_provider,
        web_search_client=web_search_client,
    )
    return graph.invoke(create_initial_state(config))


def run_multi_agent_research(
    config: ResearchConfig,
    llm_provider: BaseLLMProvider,
    web_search_client: BaseWebSearchClient,
    academic_search_client: BaseAcademicSearchClient,
) -> ResearchState:
    """Execute the full 6-agent LangGraph research workflow synchronously."""
    graph = build_multi_agent_research_graph(
        llm_provider=llm_provider,
        web_search_client=web_search_client,
        academic_search_client=academic_search_client,
    )
    return graph.invoke(create_initial_state(config))

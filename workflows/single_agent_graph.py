"""System A: single-agent research baseline as a one-node LangGraph workflow."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agents.single_agent import SingleResearchAgent
from providers.llm_provider import BaseLLMProvider
from tools.academic_search import BaseAcademicSearchClient
from tools.web_search import BaseWebSearchClient
from workflows.state import ResearchState


def build_single_agent_graph(
    llm_provider: BaseLLMProvider,
    web_search_client: BaseWebSearchClient,
    academic_search_client: BaseAcademicSearchClient,
) -> CompiledStateGraph:
    """START -> single_agent -> END, sharing ResearchState with the multi-agent graph."""
    agent = SingleResearchAgent(llm_provider, web_search_client, academic_search_client)

    def single_agent_node(state: ResearchState) -> dict[str, Any]:
        result = agent.run(config=state["config"])
        for rec in result.get("agent_executions", []):
            result["agent_statuses"] = {rec.agent_name.value: rec.status.value}
            result["agent_execution_times"] = {rec.agent_name.value: rec.duration_seconds}
        result["completed_at"] = datetime.now(timezone.utc)
        return result

    builder = StateGraph(ResearchState)
    builder.add_node("single_agent", single_agent_node)
    builder.add_edge(START, "single_agent")
    builder.add_edge("single_agent", END)
    return builder.compile()

"""Conditional routing logic for the multi-agent LangGraph research workflow."""

from __future__ import annotations

from typing import Literal

from langgraph.graph import END

from workflows.state import ResearchState


def route_after_critic(state: ResearchState) -> Literal["refine", "writer"]:
    """Route to refinement loop only when Critic requests it and retry/budget allow."""
    feedback = state.get("critic_feedback")
    config = state["config"]
    retry_count = int(state.get("retry_count", 0))

    if feedback is None:
        return "writer"

    # Note: CriticAgent already increments retry_count when setting requires_additional_research=True,
    # so we verify retry_count <= config.max_retries and follow-up queries are non-empty.
    has_followup_queries = bool(
        feedback.additional_web_queries or feedback.additional_academic_queries
    )
    if feedback.requires_additional_research and has_followup_queries and retry_count <= config.max_retries:
        return "refine"
    return "writer"


def route_from_start(state: ResearchState) -> list[str]:
    """New runs start with the Planner; continued runs start at the first unfinished agent(s)."""
    return list(state.get("resume_at") or ["planner"])


def route_after_planner(state: ResearchState) -> list[str] | str:
    """Fan out to both research agents, or stop when planning failed.

    Without a plan there are no search queries, so running the remaining agents would
    only produce an empty "insufficient evidence" report and extra failing LLM calls.
    """
    if state.get("research_plan") is None:
        return END
    return ["web_research", "academic_research"]


def route_after_mvp_planner(state: ResearchState) -> str:
    """MVP graph variant: continue to web research only when a plan exists."""
    return END if state.get("research_plan") is None else "web_research"

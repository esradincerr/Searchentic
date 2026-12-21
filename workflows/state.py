"""Strongly typed LangGraph shared research state and parallel-safe reducers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any

from typing_extensions import TypedDict, get_type_hints

from models.evidence import AnalysisResult, CriticFeedback, EvidenceRecord
from models.report import ResearchReport
from models.research import (
    AgentExecutionRecord,
    AgentName,
    AgentStatus,
    ResearchConfig,
    ResearchPlan,
)
from models.source import AcademicPublicationRecord, SourceRecord


def append_unique_strings(existing: list[str] | None, updates: list[str] | None) -> list[str]:
    """Append non-empty strings while preserving order and removing exact duplicates."""
    result = list(existing or [])
    seen = set(result)
    for item in updates or []:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def append_execution_records(
    existing: list[AgentExecutionRecord] | None,
    updates: list[AgentExecutionRecord] | None,
) -> list[AgentExecutionRecord]:
    """Accumulate agent execution telemetry chronologically."""
    return list(existing or []) + list(updates or [])


def append_dict_items(
    existing: list[dict[str, Any]] | None,
    updates: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Append structured history dictionaries chronologically."""
    return list(existing or []) + list(updates or [])


def merge_web_sources(
    existing: list[SourceRecord] | None,
    updates: list[SourceRecord] | None,
) -> list[SourceRecord]:
    """Merge web sources safely across concurrent or iterative runs without duplicates."""
    by_norm_url: dict[str, SourceRecord] = {}
    ordered: list[SourceRecord] = []
    for src in existing or []:
        key = src.normalized_url or src.url
        if key not in by_norm_url:
            by_norm_url[key] = src
            ordered.append(src)
    for src in updates or []:
        key = src.normalized_url or src.url
        if key not in by_norm_url:
            by_norm_url[key] = src
            ordered.append(src)
        else:
            # Prefer updated version with enriched evidence if source_id matches
            prev = by_norm_url[key]
            if src.source_id == prev.source_id and len(src.relevant_evidence) > len(prev.relevant_evidence):
                idx = ordered.index(prev)
                ordered[idx] = src
                by_norm_url[key] = src
    return ordered


def merge_academic_sources(
    existing: list[AcademicPublicationRecord] | None,
    updates: list[AcademicPublicationRecord] | None,
) -> list[AcademicPublicationRecord]:
    """Merge academic publications safely without duplicating DOIs or URLs."""
    by_key: dict[str, AcademicPublicationRecord] = {}
    ordered: list[AcademicPublicationRecord] = []
    for paper in existing or []:
        key = paper.doi or paper.paper_url
        if key not in by_key:
            by_key[key] = paper
            ordered.append(paper)
    for paper in updates or []:
        key = paper.doi or paper.paper_url
        if key not in by_key:
            by_key[key] = paper
            ordered.append(paper)
    return ordered


def merge_evidence_records(
    existing: list[EvidenceRecord] | None,
    updates: list[EvidenceRecord] | None,
) -> list[EvidenceRecord]:
    """Merge extracted evidence items deduplicated by evidence_id."""
    by_id: dict[str, EvidenceRecord] = {}
    ordered: list[EvidenceRecord] = []
    for ev in list(existing or []) + list(updates or []):
        if ev.evidence_id not in by_id:
            by_id[ev.evidence_id] = ev
            ordered.append(ev)
    return ordered


def merge_dicts(
    existing: dict[str, Any] | None,
    updates: dict[str, Any] | None,
) -> dict[str, Any]:
    """Shallow-merge dictionaries for status and timing maps."""
    merged = dict(existing or {})
    merged.update(updates or {})
    return merged


def accumulate_usage(
    existing: dict[str, Any] | None,
    updates: dict[str, Any] | None,
) -> dict[str, Any]:
    """Sum numeric API call and token counters across parallel or sequential nodes."""
    base = {
        "llm_calls": 0,
        "web_search_calls": 0,
        "academic_search_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    if existing:
        for key in base:
            base[key] = int(existing.get(key, 0) or 0)
    if updates:
        for key in base:
            base[key] += int(updates.get(key, 0) or 0)
    return base


class ResearchState(TypedDict, total=False):
    """Shared typed state passed across LangGraph nodes."""

    research_id: str
    config: ResearchConfig
    user_query: str
    research_objective: str
    research_depth: str
    output_language: str

    subtopics: list[str]
    web_search_queries: list[str]
    academic_search_queries: list[str]
    research_plan: ResearchPlan | None

    web_sources: Annotated[list[SourceRecord], merge_web_sources]
    academic_sources: Annotated[list[AcademicPublicationRecord], merge_academic_sources]
    extracted_evidence: Annotated[list[EvidenceRecord], merge_evidence_records]

    analysis_result: AnalysisResult | None
    critic_feedback: CriticFeedback | None
    quality_assessment: dict[str, Any]
    iteration_history: Annotated[list[dict[str, Any]], append_dict_items]
    approved: bool
    retry_count: int
    iteration: int

    agent_executions: Annotated[list[AgentExecutionRecord], append_execution_records]
    agent_statuses: Annotated[dict[str, str], merge_dicts]
    agent_execution_times: Annotated[dict[str, float], merge_dicts]
    api_usage: Annotated[dict[str, Any], accumulate_usage]
    error_logs: Annotated[list[str], append_unique_strings]

    final_report: ResearchReport | None
    resume_at: list[str]  # first node(s) of a continued run; empty for a new one
    started_at: datetime
    completed_at: datetime | None


def merge_update(state: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Apply one node's output to a state copy with the same reducers LangGraph uses.

    Needed when a run is stopped while a parallel agent is still working: LangGraph has not
    published the merged state yet, but the finished agent's sources should be kept.
    """
    hints = get_type_hints(ResearchState, include_extras=True)
    merged = dict(state)
    for key, value in update.items():
        reducer = next(iter(getattr(hints.get(key), "__metadata__", ())), None)
        merged[key] = reducer(merged.get(key), value) if reducer else value
    return merged


def create_initial_state(config: ResearchConfig) -> ResearchState:
    """Construct the initial ResearchState for a new research run."""
    initial_statuses = {
        AgentName.PLANNER.value: AgentStatus.PENDING.value,
        AgentName.WEB_RESEARCH.value: AgentStatus.PENDING.value,
        AgentName.ACADEMIC_RESEARCH.value: (
            AgentStatus.PENDING.value if config.include_academic else AgentStatus.SKIPPED.value
        ),
        AgentName.ANALYSIS.value: AgentStatus.PENDING.value,
        AgentName.CRITIC.value: AgentStatus.PENDING.value,
        AgentName.WRITER.value: AgentStatus.PENDING.value,
    }
    return ResearchState(
        research_id=config.research_id,
        config=config,
        user_query=config.query,
        research_objective="",
        research_depth=config.depth.value,
        output_language=config.language.value,
        subtopics=[],
        web_search_queries=[],
        academic_search_queries=[],
        research_plan=None,
        web_sources=[],
        academic_sources=[],
        extracted_evidence=[],
        analysis_result=None,
        critic_feedback=None,
        quality_assessment={},
        iteration_history=[],
        approved=False,
        retry_count=0,
        iteration=1,
        agent_executions=[],
        agent_statuses=initial_statuses,
        agent_execution_times={},
        api_usage=accumulate_usage(None, None),
        error_logs=[],
        final_report=None,
        resume_at=[],
        started_at=datetime.now(timezone.utc),
        completed_at=None,
    )

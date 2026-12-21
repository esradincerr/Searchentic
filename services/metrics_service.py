"""MetricsService: aggregate analytics computed only from stored research sessions.

No metric is synthesized: when data is unavailable (e.g. providers that do not
report token usage, or pricing that is not configured) the value is ``None``.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import case, func, select

from database.database import get_session, init_db
from database.models import (
    AcademicPublication,
    AgentExecution,
    ResearchIteration,
    ResearchSession,
    Source,
)

logger = logging.getLogger("researchai.services.metrics")


class AgentDurationStat(BaseModel):
    agent_name: str
    executions: int
    avg_duration_sec: float
    total_duration_sec: float
    failures: int


class AnalyticsSummary(BaseModel):
    """Dashboard analytics derived from the research database."""

    total_sessions: int = 0
    completed_sessions: int = 0
    failed_sessions: int = 0
    running_sessions: int = 0
    avg_duration_sec: float | None = None
    total_web_sources: int = 0
    total_academic_sources: int = 0
    avg_sources_per_session: float | None = None
    total_refinements: int = 0
    avg_refinements_per_session: float | None = None
    refinement_distribution: dict[int, int] = Field(default_factory=dict)
    sessions_with_token_data: int = 0
    total_tokens: int | None = None
    avg_tokens_per_session: float | None = None
    sessions_with_cost_data: int = 0
    total_estimated_cost_usd: float | None = None
    avg_final_quality_score: float | None = None
    depth_distribution: dict[str, int] = Field(default_factory=dict)
    language_distribution: dict[str, int] = Field(default_factory=dict)
    provider_distribution: dict[str, int] = Field(default_factory=dict)
    agent_durations: list[AgentDurationStat] = Field(default_factory=list)


class MetricsService:
    """Compute aggregate analytics for the Searchentic dashboard."""

    def __init__(self) -> None:
        init_db()

    def get_analytics(self) -> AnalyticsSummary:
        with get_session() as db:
            status_counts = dict(
                db.execute(
                    select(ResearchSession.status, func.count(ResearchSession.id)).group_by(
                        ResearchSession.status
                    )
                ).all()
            )
            total = int(sum(status_counts.values()))
            if total == 0:
                return AnalyticsSummary()

            avg_duration = db.execute(
                select(func.avg(ResearchSession.total_duration_sec)).where(
                    ResearchSession.status == "completed",
                    ResearchSession.total_duration_sec.is_not(None),
                )
            ).scalar_one()

            web_total = int(db.execute(select(func.count(Source.id))).scalar_one())
            acad_total = int(db.execute(select(func.count(AcademicPublication.id))).scalar_one())

            refinement_rows = db.execute(
                select(ResearchSession.retry_count, func.count(ResearchSession.id)).group_by(
                    ResearchSession.retry_count
                )
            ).all()
            refinement_distribution = {int(r): int(n) for r, n in refinement_rows}
            total_refinements = sum(r * n for r, n in refinement_distribution.items())

            token_rows = db.execute(
                select(func.count(ResearchSession.id), func.sum(ResearchSession.total_tokens)).where(
                    ResearchSession.total_tokens > 0
                )
            ).one()
            token_sessions = int(token_rows[0] or 0)
            token_sum = int(token_rows[1] or 0)

            cost_rows = db.execute(
                select(
                    func.count(ResearchSession.id), func.sum(ResearchSession.estimated_cost_usd)
                ).where(ResearchSession.estimated_cost_usd.is_not(None))
            ).one()
            cost_sessions = int(cost_rows[0] or 0)

            # Average of each session's *final* (highest-numbered) Critic iteration score.
            last_iter = (
                select(
                    ResearchIteration.session_id,
                    func.max(ResearchIteration.iteration_number).label("last_n"),
                )
                .group_by(ResearchIteration.session_id)
                .subquery()
            )
            avg_quality = db.execute(
                select(func.avg(ResearchIteration.overall_quality_score)).join(
                    last_iter,
                    (ResearchIteration.session_id == last_iter.c.session_id)
                    & (ResearchIteration.iteration_number == last_iter.c.last_n),
                )
            ).scalar_one()

            def _distribution(column: Any) -> dict[str, int]:
                rows = db.execute(
                    select(column, func.count(ResearchSession.id)).group_by(column)
                ).all()
                return {str(k): int(v) for k, v in rows}

            agent_rows = db.execute(
                select(
                    AgentExecution.agent_name,
                    func.count(AgentExecution.id),
                    func.avg(AgentExecution.duration_sec),
                    func.sum(AgentExecution.duration_sec),
                    func.sum(case((AgentExecution.status == "failed", 1), else_=0)),
                )
                .where(AgentExecution.status != "skipped")
                .group_by(AgentExecution.agent_name)
                .order_by(AgentExecution.agent_name)
            ).all()

            return AnalyticsSummary(
                total_sessions=total,
                completed_sessions=int(status_counts.get("completed", 0)),
                failed_sessions=int(status_counts.get("failed", 0)),
                running_sessions=int(status_counts.get("running", 0)),
                avg_duration_sec=round(float(avg_duration), 3) if avg_duration is not None else None,
                total_web_sources=web_total,
                total_academic_sources=acad_total,
                avg_sources_per_session=round((web_total + acad_total) / total, 2),
                total_refinements=total_refinements,
                avg_refinements_per_session=round(total_refinements / total, 2),
                refinement_distribution=refinement_distribution,
                sessions_with_token_data=token_sessions,
                total_tokens=token_sum if token_sessions else None,
                avg_tokens_per_session=round(token_sum / token_sessions, 1) if token_sessions else None,
                sessions_with_cost_data=cost_sessions,
                total_estimated_cost_usd=(
                    round(float(cost_rows[1]), 6) if cost_sessions else None
                ),
                avg_final_quality_score=(
                    round(float(avg_quality), 2) if avg_quality is not None else None
                ),
                depth_distribution=_distribution(ResearchSession.depth),
                language_distribution=_distribution(ResearchSession.language),
                provider_distribution=_distribution(ResearchSession.llm_provider),
                agent_durations=[
                    AgentDurationStat(
                        agent_name=name,
                        executions=int(count),
                        avg_duration_sec=round(float(avg or 0.0), 4),
                        total_duration_sec=round(float(tot or 0.0), 4),
                        failures=int(fails or 0),
                    )
                    for name, count, avg, tot, fails in agent_rows
                ],
            )

    def get_session_timeline(self, research_id: str) -> list[dict[str, Any]]:
        """Chronological agent execution timeline for one session."""
        with get_session() as db:
            rows = db.execute(
                select(AgentExecution)
                .join(ResearchSession)
                .where(ResearchSession.research_id == research_id)
                .order_by(AgentExecution.started_at, AgentExecution.id)
            ).scalars()
            return [
                {
                    "agent": r.agent_name,
                    "iteration": r.iteration,
                    "status": r.status,
                    "task": r.task_description,
                    "duration_sec": r.duration_sec,
                    "sources_collected": r.sources_collected,
                    "tokens_used": r.tokens_used,
                    "started_at": r.started_at,
                    "completed_at": r.completed_at,
                }
                for r in rows
            ]

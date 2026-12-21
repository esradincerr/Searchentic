"""Repositories mapping Searchentic domain snapshots to and from ORM rows.

Repositories receive a live SQLAlchemy ``Session`` and never commit: transaction
control belongs to the caller (``database.database.get_session``), so a failed
save rolls back atomically. Read methods return Pydantic models, never ORM rows,
so callers can use results after the session is closed.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import case, delete, func, or_, select
from sqlalchemy.orm import Session, selectinload

from database.models import (
    AcademicPublication,
    AgentExecution,
    EvaluationResult,
    Evidence,
    ResearchIteration,
    ResearchReport,
    ResearchSession,
    Source,
)
from models.evidence import AnalysisResult, CriticFeedback, EvidenceRecord
from models.report import ResearchReport as ReportModel
from models.research import AgentExecutionRecord, ApiUsageStats, ResearchPlan
from models.session import (
    STOPPED_MESSAGE,
    IterationRecord,
    ResearchSessionSummary,
    ResearchSnapshot,
    SessionStatus,
)
from models.source import AcademicPublicationRecord, SourceRecord

logger = logging.getLogger("researchai.database.repositories")

_CHILD_MODELS = (
    Source,
    AcademicPublication,
    Evidence,
    ResearchReport,
    AgentExecution,
    ResearchIteration,
)


def as_utc(value: datetime | None) -> datetime | None:
    """SQLite drops tzinfo; re-attach UTC to naive datetimes read from the database."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class ResearchRepository:
    """Persistence for the research-session aggregate (session + all child records)."""

    def __init__(self, session: Session) -> None:
        self._s = session

    # ------------------------------------------------------------------ writes

    def save_snapshot(self, snapshot: ResearchSnapshot) -> list[str]:
        """Insert or fully replace a session and its child records from ``snapshot``.

        Returns integrity warnings raised during the save (for example evidence that
        references a source that is not part of the session). Warnings are also stored
        in the session's error log so they are never silently dropped.
        """
        row = self._get_row(snapshot.research_id)
        if row is None:
            row = ResearchSession(research_id=snapshot.research_id, query=snapshot.query)
            self._s.add(row)
        warnings = self._integrity_warnings(snapshot)
        self._apply_session_fields(row, snapshot, warnings)
        self._s.flush()

        # Replace child rows: the snapshot is the source of truth for the aggregate.
        for model in _CHILD_MODELS:
            self._s.execute(delete(model).where(model.session_id == row.id))
        self._s.expire(row)

        self._insert_children(row.id, snapshot)
        self._s.flush()
        for warning in warnings:
            logger.warning("Persistence warning for %s: %s", snapshot.research_id, warning)
        return warnings

    def mark_status(self, research_id: str, status: SessionStatus) -> bool:
        row = self._get_row(research_id)
        if row is None:
            return False
        row.status = status.value
        if status in (SessionStatus.COMPLETED, SessionStatus.FAILED) and row.completed_at is None:
            row.completed_at = datetime.now(timezone.utc)
        return True

    def delete(self, research_id: str) -> bool:
        """Delete a session; FK cascades remove every session-specific child row."""
        row = self._get_row(research_id)
        if row is None:
            return False
        self._s.delete(row)
        self._s.flush()
        return True

    # ------------------------------------------------------------------- reads

    def exists(self, research_id: str) -> bool:
        return self._get_row(research_id) is not None

    def count(self) -> int:
        return int(self._s.execute(select(func.count(ResearchSession.id))).scalar_one())

    def get_snapshot(self, research_id: str) -> ResearchSnapshot | None:
        stmt = (
            select(ResearchSession)
            .where(ResearchSession.research_id == research_id)
            .options(
                selectinload(ResearchSession.sources),
                selectinload(ResearchSession.academic_publications),
                selectinload(ResearchSession.evidences),
                selectinload(ResearchSession.report),
                selectinload(ResearchSession.agent_executions),
                selectinload(ResearchSession.iterations),
            )
        )
        row = self._s.execute(stmt).scalar_one_or_none()
        return self._to_snapshot(row) if row is not None else None

    def list_summaries(
        self,
        *,
        search: str | None = None,
        status: SessionStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ResearchSessionSummary]:
        """List sessions newest first, optionally filtered by text search and status."""
        stmt = (
            select(ResearchSession)
            .options(
                selectinload(ResearchSession.report),
                selectinload(ResearchSession.iterations),
            )
            .order_by(ResearchSession.created_at.desc(), ResearchSession.id.desc())
        )
        if search and search.strip():
            pattern = f"%{_escape_like(search.strip())}%"
            stmt = stmt.outerjoin(ResearchReport).where(
                or_(
                    ResearchSession.query.ilike(pattern, escape="\\"),
                    ResearchSession.objective.ilike(pattern, escape="\\"),
                    ResearchReport.title.ilike(pattern, escape="\\"),
                )
            )
        if status is not None:
            stmt = stmt.where(ResearchSession.status == status.value)
        stmt = stmt.offset(max(0, offset)).limit(max(1, min(limit, 500)))
        rows = list(self._s.execute(stmt).scalars().unique().all())

        ids = [r.id for r in rows]
        web_counts = self._count_by_session(Source, ids)
        acad_counts = self._count_by_session(AcademicPublication, ids)
        return [self._to_summary(r, web_counts.get(r.id, 0), acad_counts.get(r.id, 0)) for r in rows]

    # ---------------------------------------------------------------- helpers

    def _get_row(self, research_id: str) -> ResearchSession | None:
        stmt = select(ResearchSession).where(ResearchSession.research_id == research_id)
        return self._s.execute(stmt).scalar_one_or_none()

    def _count_by_session(self, model: Any, session_ids: list[int]) -> dict[int, int]:
        if not session_ids:
            return {}
        stmt = (
            select(model.session_id, func.count(model.id))
            .where(model.session_id.in_(session_ids))
            .group_by(model.session_id)
        )
        return {sid: int(n) for sid, n in self._s.execute(stmt).all()}

    @staticmethod
    def _integrity_warnings(snapshot: ResearchSnapshot) -> list[str]:
        warnings: list[str] = []
        known = snapshot.source_ids
        orphaned = sorted({ev.evidence_id for ev in snapshot.evidence if ev.source_id not in known})
        if orphaned:
            warnings.append(
                f"Skipped {len(orphaned)} evidence record(s) referencing unknown sources: "
                f"{orphaned[:10]}"
            )
        if snapshot.report is not None:
            missing = sorted(
                {b.source_id for b in snapshot.report.bibliography if b.source_id not in known}
            )
            if missing:
                warnings.append(f"Report bibliography references unknown source IDs: {missing}")
        return warnings

    @staticmethod
    def _apply_session_fields(
        row: ResearchSession, snap: ResearchSnapshot, warnings: list[str]
    ) -> None:
        usage = snap.api_usage
        row.query = snap.query
        row.objective = snap.objective
        row.depth = snap.depth.value
        row.language = snap.language.value
        row.status = snap.status.value
        row.architecture = snap.architecture.value
        row.llm_provider = snap.llm_provider
        row.model_name = snap.model_name
        row.include_academic = snap.include_academic
        row.is_demo = snap.is_demo
        row.retry_count = snap.retry_count
        row.total_duration_sec = snap.total_duration_sec
        row.total_tokens = usage.total_tokens
        row.total_api_calls = usage.total_api_calls
        row.estimated_cost_usd = usage.estimated_cost_usd
        row.config_json = snap.config
        row.plan_json = snap.plan.model_dump(mode="json") if snap.plan else None
        row.analysis_json = snap.analysis.model_dump(mode="json") if snap.analysis else None
        row.quality_assessment_json = snap.quality_assessment
        row.api_usage_json = usage.model_dump(mode="json")
        logs = list(snap.error_logs)
        for warning in warnings:
            if warning not in logs:
                logs.append(warning)
        row.error_logs_json = logs
        row.created_at = snap.created_at
        row.completed_at = snap.completed_at

    def _insert_children(self, session_pk: int, snap: ResearchSnapshot) -> None:
        for src in snap.web_sources:
            self._s.add(
                Source(
                    session_id=session_pk,
                    source_uid=src.source_id,
                    title=src.title,
                    url=src.url,
                    normalized_url=src.normalized_url,
                    domain=src.domain,
                    author=src.author,
                    published_date=src.published_date,
                    source_type=src.source_type.value,
                    relevance_score=src.relevance_score,
                    content=src.retrieved_content,
                    relevant_evidence=src.relevant_evidence,
                    retrieved_at=src.retrieved_at,
                )
            )
        for paper in snap.academic_sources:
            self._s.add(
                AcademicPublication(
                    session_id=session_pk,
                    source_uid=paper.source_id,
                    title=paper.paper_title,
                    authors=list(paper.authors),
                    publication_year=paper.publication_year,
                    abstract=paper.abstract,
                    doi=paper.doi,
                    paper_url=paper.paper_url,
                    pdf_url=paper.pdf_url,
                    access_level=paper.access_level.value,
                    provider=paper.provider,
                    venue=paper.venue,
                    is_preprint=paper.is_preprint,
                    relevance_score=paper.relevance_score,
                    relevant_findings=paper.relevant_findings,
                    retrieved_at=paper.retrieved_at,
                )
            )
        known = snap.source_ids
        for ev in snap.evidence:
            if ev.source_id not in known:
                continue
            self._s.add(
                Evidence(
                    session_id=session_pk,
                    evidence_uid=ev.evidence_id,
                    source_uid=ev.source_id,
                    subtopic=ev.subtopic,
                    excerpt=ev.excerpt,
                    relevance_note=ev.relevance_note,
                    confidence=ev.confidence,
                )
            )
        for rec in snap.agent_executions:
            self._s.add(
                AgentExecution(
                    session_id=session_pk,
                    agent_name=rec.agent_name.value,
                    iteration=rec.iteration,
                    status=rec.status.value,
                    task_description=rec.current_task,
                    duration_sec=rec.duration_seconds,
                    sources_collected=rec.sources_collected,
                    tokens_used=rec.tokens_used,
                    output_summary=rec.output_summary,
                    error_message=rec.error_message,
                    started_at=rec.started_at,
                    completed_at=rec.completed_at,
                )
            )
        for it in snap.iterations:
            self._s.add(
                ResearchIteration(
                    session_id=session_pk,
                    iteration_number=it.iteration,
                    overall_quality_score=it.overall_quality_score,
                    topic_coverage_score=it.topic_coverage_score,
                    evidence_support_score=it.evidence_support_score,
                    source_diversity_score=it.source_diversity_score,
                    approved=it.approved,
                    requires_additional_research=it.requires_additional_research,
                    feedback=it.feedback.model_dump(mode="json") if it.feedback else {},
                )
            )
        if snap.report is not None:
            rep = snap.report
            cv = rep.citation_validation
            self._s.add(
                ResearchReport(
                    session_id=session_pk,
                    title=rep.title,
                    language=rep.language.value,
                    executive_summary=rep.executive_summary,
                    markdown_content=rep.markdown_content,
                    sections=[s.model_dump(mode="json") for s in rep.sections],
                    key_findings=list(rep.key_findings),
                    contradictory_findings=list(rep.contradictory_findings),
                    limitations=list(rep.limitations),
                    bibliography=[b.model_dump(mode="json") for b in rep.bibliography],
                    citation_validation=cv.model_dump(mode="json") if cv else None,
                    citations_valid=bool(cv.is_valid) if cv else False,
                    generated_at=rep.generated_at,
                )
            )

    @staticmethod
    def _to_snapshot(row: ResearchSession) -> ResearchSnapshot:
        report: ReportModel | None = None
        if row.report is not None:
            rep = row.report
            report = ReportModel.model_validate(
                {
                    "research_id": row.research_id,
                    "title": rep.title,
                    "executive_summary": rep.executive_summary,
                    "sections": rep.sections or [],
                    "key_findings": rep.key_findings or [],
                    "contradictory_findings": rep.contradictory_findings or [],
                    "limitations": rep.limitations or [],
                    "bibliography": rep.bibliography or [],
                    "markdown_content": rep.markdown_content,
                    "language": rep.language,
                    "citation_validation": rep.citation_validation,
                    "generated_at": as_utc(rep.generated_at),
                }
            )

        return ResearchSnapshot(
            research_id=row.research_id,
            query=row.query,
            objective=row.objective,
            depth=row.depth,
            language=row.language,
            status=row.status,
            architecture=row.architecture,
            llm_provider=row.llm_provider,
            model_name=row.model_name,
            include_academic=row.include_academic,
            is_demo=row.is_demo,
            config=row.config_json or {},
            plan=ResearchPlan.model_validate(row.plan_json) if row.plan_json else None,
            web_sources=[
                SourceRecord(
                    source_id=s.source_uid,
                    title=s.title,
                    url=s.url,
                    normalized_url=s.normalized_url,
                    domain=s.domain,
                    author=s.author,
                    published_date=s.published_date,
                    retrieved_content=s.content,
                    relevant_evidence=s.relevant_evidence,
                    relevance_score=s.relevance_score,
                    source_type=s.source_type,
                    retrieved_at=as_utc(s.retrieved_at),
                )
                for s in sorted(row.sources, key=lambda x: x.id)
            ],
            academic_sources=[
                AcademicPublicationRecord(
                    source_id=p.source_uid,
                    paper_title=p.title,
                    authors=list(p.authors or []),
                    publication_year=p.publication_year,
                    abstract=p.abstract,
                    doi=p.doi,
                    paper_url=p.paper_url,
                    pdf_url=p.pdf_url,
                    relevant_findings=p.relevant_findings,
                    access_level=p.access_level,
                    provider=p.provider,
                    venue=p.venue,
                    is_preprint=p.is_preprint,
                    relevance_score=p.relevance_score,
                    retrieved_at=as_utc(p.retrieved_at),
                )
                for p in sorted(row.academic_publications, key=lambda x: x.id)
            ],
            evidence=[
                EvidenceRecord(
                    evidence_id=e.evidence_uid,
                    source_id=e.source_uid,
                    subtopic=e.subtopic,
                    excerpt=e.excerpt,
                    relevance_note=e.relevance_note,
                    confidence=e.confidence,
                )
                for e in sorted(row.evidences, key=lambda x: x.id)
            ],
            analysis=AnalysisResult.model_validate(row.analysis_json) if row.analysis_json else None,
            iterations=[
                IterationRecord(
                    iteration=i.iteration_number,
                    overall_quality_score=i.overall_quality_score,
                    topic_coverage_score=i.topic_coverage_score,
                    evidence_support_score=i.evidence_support_score,
                    source_diversity_score=i.source_diversity_score,
                    approved=i.approved,
                    requires_additional_research=i.requires_additional_research,
                    feedback=CriticFeedback.model_validate(i.feedback) if i.feedback else None,
                )
                for i in row.iterations
            ],
            quality_assessment=row.quality_assessment_json or {},
            agent_executions=[
                AgentExecutionRecord(
                    agent_name=a.agent_name,
                    iteration=a.iteration,
                    status=a.status,
                    current_task=a.task_description,
                    duration_seconds=a.duration_sec,
                    sources_collected=a.sources_collected,
                    tokens_used=a.tokens_used,
                    output_summary=a.output_summary,
                    error_message=a.error_message,
                    started_at=as_utc(a.started_at),
                    completed_at=as_utc(a.completed_at),
                )
                for a in sorted(row.agent_executions, key=lambda x: (as_utc(x.started_at), x.id))
            ],
            api_usage=ApiUsageStats.model_validate(row.api_usage_json or {}),
            error_logs=list(row.error_logs_json or []),
            report=report,
            retry_count=row.retry_count,
            total_duration_sec=row.total_duration_sec,
            created_at=as_utc(row.created_at),
            completed_at=as_utc(row.completed_at),
        )

    @staticmethod
    def _to_summary(row: ResearchSession, web_count: int, acad_count: int) -> ResearchSessionSummary:
        last_iteration = row.iterations[-1] if row.iterations else None
        return ResearchSessionSummary(
            research_id=row.research_id,
            query=row.query,
            objective=row.objective,
            depth=row.depth,
            language=row.language,
            stopped_by_user=STOPPED_MESSAGE in (row.error_logs_json or []),
            can_resume=(
                row.architecture == "multi_agent"
                and row.report is None
                and (row.status == "failed" or (row.status == "running" and row.plan_json is not None))
            ),
            status=row.status,
            architecture=row.architecture,
            llm_provider=row.llm_provider,
            model_name=row.model_name,
            is_demo=row.is_demo,
            report_title=row.report.title if row.report else None,
            citations_valid=row.report.citations_valid if row.report else None,
            overall_quality_score=(
                last_iteration.overall_quality_score if last_iteration else None
            ),
            web_source_count=web_count,
            academic_source_count=acad_count,
            retry_count=row.retry_count,
            total_tokens=row.total_tokens,
            total_duration_sec=row.total_duration_sec,
            created_at=as_utc(row.created_at),
            completed_at=as_utc(row.completed_at),
        )


class EvaluationRepository:
    """Persist and read benchmark evaluation results (used by Phase 6)."""

    def __init__(self, session: Session) -> None:
        self._s = session

    def add(
        self,
        research_id: str,
        *,
        benchmark_run_id: str,
        benchmark_question_id: str,
        architecture_type: str,
        model_name: str,
        metrics: dict[str, Any],
        metric_provenance: dict[str, str],
        human_review: dict[str, Any] | None = None,
        llm_judge: dict[str, Any] | None = None,
        details: dict[str, Any] | None = None,
    ) -> int:
        session_row = self._s.execute(
            select(ResearchSession).where(ResearchSession.research_id == research_id)
        ).scalar_one_or_none()
        if session_row is None:
            raise ValueError(f"Unknown research session: {research_id!r}")
        allowed = {
            "topic_coverage",
            "citation_validity",
            "evidence_support",
            "source_diversity",
            "unsupported_claim_rate",
            "execution_time_sec",
            "api_calls",
            "total_tokens",
            "estimated_cost_usd",
        }
        unknown = set(metrics) - allowed
        if unknown:
            raise ValueError(f"Unknown evaluation metric fields: {sorted(unknown)}")
        row = EvaluationResult(
            session_id=session_row.id,
            benchmark_run_id=benchmark_run_id,
            benchmark_question_id=benchmark_question_id,
            architecture_type=architecture_type,
            model_name=model_name,
            metric_provenance=metric_provenance,
            human_review=human_review,
            llm_judge=llm_judge,
            details=details,
            **metrics,
        )
        self._s.add(row)
        self._s.flush()
        return row.id

    def set_human_review(self, evaluation_id: int, review: dict[str, Any]) -> bool:
        row = self._s.get(EvaluationResult, evaluation_id)
        if row is None:
            return False
        row.human_review = review
        return True

    def list_results(self, benchmark_run_id: str | None = None) -> list[dict[str, Any]]:
        stmt = (
            select(EvaluationResult, ResearchSession.research_id)
            .join(ResearchSession)
            .order_by(EvaluationResult.created_at, EvaluationResult.id)
        )
        if benchmark_run_id:
            stmt = stmt.where(EvaluationResult.benchmark_run_id == benchmark_run_id)
        results: list[dict[str, Any]] = []
        for row, research_id in self._s.execute(stmt).all():
            results.append(
                {
                    "id": row.id,
                    "research_id": research_id,
                    "benchmark_run_id": row.benchmark_run_id,
                    "benchmark_question_id": row.benchmark_question_id,
                    "architecture_type": row.architecture_type,
                    "model_name": row.model_name,
                    "topic_coverage": row.topic_coverage,
                    "citation_validity": row.citation_validity,
                    "evidence_support": row.evidence_support,
                    "source_diversity": row.source_diversity,
                    "unsupported_claim_rate": row.unsupported_claim_rate,
                    "execution_time_sec": row.execution_time_sec,
                    "api_calls": row.api_calls,
                    "total_tokens": row.total_tokens,
                    "estimated_cost_usd": row.estimated_cost_usd,
                    "metric_provenance": row.metric_provenance or {},
                    "human_review": row.human_review,
                    "llm_judge": row.llm_judge,
                    "details": row.details,
                    "created_at": as_utc(row.created_at),
                }
            )
        return results

    def list_runs(self) -> list[dict[str, Any]]:
        """One row per benchmark run: id, size, model, demo flag, first/last timestamps."""
        stmt = (
            select(
                EvaluationResult.benchmark_run_id,
                func.count(EvaluationResult.id),
                func.min(EvaluationResult.created_at),
                func.max(EvaluationResult.created_at),
                func.max(EvaluationResult.model_name),
                func.max(case((ResearchSession.is_demo.is_(True), 1), else_=0)),
                func.count(EvaluationResult.human_review),
            )
            .join(ResearchSession)
            .group_by(EvaluationResult.benchmark_run_id)
            .order_by(func.max(EvaluationResult.created_at).desc())
        )
        return [
            {
                "benchmark_run_id": run_id,
                "results": int(n),
                "started_at": as_utc(first),
                "finished_at": as_utc(last),
                "model_name": model,
                "is_demo": bool(demo),
                "human_reviews": int(reviews),
            }
            for run_id, n, first, last, model, demo, reviews in self._s.execute(stmt).all()
        ]


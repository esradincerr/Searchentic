"""SQLAlchemy 2.0 ORM models for the Searchentic persistence layer.

Tables:
  - research_sessions      one row per research run (configuration, status, usage)
  - sources                web sources retrieved per session
  - academic_publications  arXiv / OpenAlex papers retrieved per session
  - evidences              evidence excerpts linked to a session source
  - research_reports       final generated report per session (0..1)
  - agent_executions       per-agent execution telemetry rows
  - research_iterations    Critic assessment per refinement iteration
  - evaluation_results     benchmark evaluation records (Phase 6)

Every child table references ``research_sessions.id`` with ``ON DELETE CASCADE``
and the ORM relationships use ``cascade="all, delete-orphan"`` so deleting a
session never leaves orphaned session-specific rows.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""


def _session_fk() -> Mapped[int]:
    return mapped_column(
        Integer,
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )


# ---------------------------------------------------------------------------
# ResearchSession
# ---------------------------------------------------------------------------


class ResearchSession(Base):
    """One row per research workflow invocation."""

    __tablename__ = "research_sessions"
    __table_args__ = (
        CheckConstraint("depth IN ('quick', 'standard', 'deep')", name="ck_session_depth"),
        CheckConstraint("language IN ('en', 'tr')", name="ck_session_language"),
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed')", name="ck_session_status"
        ),
        CheckConstraint("retry_count >= 0", name="ck_session_retry_nonneg"),
        Index("ix_research_sessions_created_at", "created_at"),
        Index("ix_research_sessions_status", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    research_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    objective: Mapped[str | None] = mapped_column(Text, nullable=True)
    depth: Mapped[str] = mapped_column(String(16), default="standard", nullable=False)
    language: Mapped[str] = mapped_column(String(8), default="en", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    architecture: Mapped[str] = mapped_column(String(32), default="multi_agent", nullable=False)
    llm_provider: Mapped[str] = mapped_column(String(32), default="gemini", nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    include_academic: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    retry_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_api_calls: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    estimated_cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Structured, secret-free JSON payloads
    config_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    plan_json: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    analysis_json: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    quality_assessment_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, default=dict, nullable=False
    )
    api_usage_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    error_logs_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now_utc, nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    sources: Mapped[list[Source]] = relationship(
        back_populates="session", cascade="all, delete-orphan", passive_deletes=True
    )
    academic_publications: Mapped[list[AcademicPublication]] = relationship(
        back_populates="session", cascade="all, delete-orphan", passive_deletes=True
    )
    evidences: Mapped[list[Evidence]] = relationship(
        back_populates="session", cascade="all, delete-orphan", passive_deletes=True
    )
    report: Mapped[ResearchReport | None] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
        uselist=False,
    )
    agent_executions: Mapped[list[AgentExecution]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="AgentExecution.started_at",
    )
    iterations: Mapped[list[ResearchIteration]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="ResearchIteration.iteration_number",
    )
    evaluation_results: Mapped[list[EvaluationResult]] = relationship(
        back_populates="session", cascade="all, delete-orphan", passive_deletes=True
    )

    def __repr__(self) -> str:
        return (
            f"<ResearchSession id={self.id} research_id={self.research_id!r} "
            f"status={self.status!r}>"
        )


# ---------------------------------------------------------------------------
# Source (web sources)
# ---------------------------------------------------------------------------


class Source(Base):
    """Web source retrieved during a research session."""

    __tablename__ = "sources"
    __table_args__ = (
        UniqueConstraint("session_id", "source_uid", name="uq_session_source_uid"),
        CheckConstraint(
            "relevance_score >= 0 AND relevance_score <= 1", name="ck_source_relevance_range"
        ),
        Index("ix_sources_normalized_url", "normalized_url"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = _session_fk()
    source_uid: Mapped[str] = mapped_column(String(32), nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    url: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_url: Mapped[str] = mapped_column(Text, nullable=False, default="")
    domain: Mapped[str] = mapped_column(String(256), nullable=False, default="")
    author: Mapped[str | None] = mapped_column(Text, nullable=True)
    published_date: Mapped[str | None] = mapped_column(String(64), nullable=True)
    source_type: Mapped[str] = mapped_column(String(32), default="web", nullable=False)
    relevance_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False, default="")
    relevant_evidence: Mapped[str] = mapped_column(Text, nullable=False, default="")
    retrieved_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now_utc, nullable=False
    )

    session: Mapped[ResearchSession] = relationship(back_populates="sources")

    def __repr__(self) -> str:
        return f"<Source uid={self.source_uid!r} domain={self.domain!r}>"


# ---------------------------------------------------------------------------
# AcademicPublication
# ---------------------------------------------------------------------------


class AcademicPublication(Base):
    """Academic paper retrieved from arXiv or OpenAlex."""

    __tablename__ = "academic_publications"
    __table_args__ = (
        UniqueConstraint("session_id", "source_uid", name="uq_session_acad_source_uid"),
        CheckConstraint(
            "access_level IN ('abstract', 'full_text')", name="ck_acad_access_level"
        ),
        CheckConstraint(
            "relevance_score >= 0 AND relevance_score <= 1", name="ck_acad_relevance_range"
        ),
        Index("ix_academic_publications_doi", "doi"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = _session_fk()
    source_uid: Mapped[str] = mapped_column(String(32), nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    authors: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    publication_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    abstract: Mapped[str] = mapped_column(Text, nullable=False, default="")
    doi: Mapped[str | None] = mapped_column(String(256), nullable=True)
    paper_url: Mapped[str] = mapped_column(Text, nullable=False)
    pdf_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    access_level: Mapped[str] = mapped_column(String(32), default="abstract", nullable=False)
    provider: Mapped[str] = mapped_column(String(32), default="arxiv", nullable=False)
    venue: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_preprint: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    relevance_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    relevant_findings: Mapped[str] = mapped_column(Text, nullable=False, default="")
    retrieved_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now_utc, nullable=False
    )

    session: Mapped[ResearchSession] = relationship(back_populates="academic_publications")

    def __repr__(self) -> str:
        return f"<AcademicPublication uid={self.source_uid!r} year={self.publication_year}>"


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------


class Evidence(Base):
    """Evidence excerpt extracted from a registered session source.

    ``source_uid`` refers to either a ``sources`` or an ``academic_publications``
    row of the same session. Because it can target two tables, the link is
    validated deterministically by the repository at write time instead of by
    a database foreign key.
    """

    __tablename__ = "evidences"
    __table_args__ = (
        UniqueConstraint("session_id", "evidence_uid", name="uq_session_evidence_uid"),
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_evidence_confidence"),
        Index("ix_evidences_session_source", "session_id", "source_uid"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = _session_fk()
    evidence_uid: Mapped[str] = mapped_column(String(64), nullable=False)
    source_uid: Mapped[str] = mapped_column(String(32), nullable=False)
    subtopic: Mapped[str] = mapped_column(Text, nullable=False)
    excerpt: Mapped[str] = mapped_column(Text, nullable=False)
    relevance_note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    confidence: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)

    session: Mapped[ResearchSession] = relationship(back_populates="evidences")

    def __repr__(self) -> str:
        return f"<Evidence uid={self.evidence_uid!r} source={self.source_uid!r}>"


# ---------------------------------------------------------------------------
# ResearchReport
# ---------------------------------------------------------------------------


class ResearchReport(Base):
    """Final research report generated by the Writer Agent (at most one per session)."""

    __tablename__ = "research_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    title: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str] = mapped_column(String(8), default="en", nullable=False)
    executive_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    markdown_content: Mapped[str] = mapped_column(Text, nullable=False, default="")
    sections: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    key_findings: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    contradictory_findings: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    limitations: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    bibliography: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    citation_validation: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    citations_valid: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    generated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now_utc, nullable=False
    )

    session: Mapped[ResearchSession] = relationship(back_populates="report")

    def __repr__(self) -> str:
        return (
            f"<ResearchReport session_id={self.session_id} "
            f"citations_valid={self.citations_valid}>"
        )


# ---------------------------------------------------------------------------
# AgentExecution
# ---------------------------------------------------------------------------


class AgentExecution(Base):
    """Per-agent execution telemetry for a session."""

    __tablename__ = "agent_executions"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'skipped', 'failed')",
            name="ck_agent_status",
        ),
        CheckConstraint("duration_sec >= 0", name="ck_agent_duration_nonneg"),
        Index("ix_agent_executions_agent_name", "agent_name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = _session_fk()
    agent_name: Mapped[str] = mapped_column(String(64), nullable=False)
    iteration: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    task_description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    duration_sec: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    sources_collected: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    tokens_used: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    output_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now_utc, nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    session: Mapped[ResearchSession] = relationship(back_populates="agent_executions")

    def __repr__(self) -> str:
        return (
            f"<AgentExecution agent={self.agent_name!r} iter={self.iteration} "
            f"status={self.status!r}>"
        )


# ---------------------------------------------------------------------------
# ResearchIteration (Critic assessment per refinement loop)
# ---------------------------------------------------------------------------


class ResearchIteration(Base):
    """Heuristic quality scores from the Critic Agent per research iteration."""

    __tablename__ = "research_iterations"
    __table_args__ = (
        UniqueConstraint("session_id", "iteration_number", name="uq_session_iteration"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = _session_fk()
    iteration_number: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    overall_quality_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    topic_coverage_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    evidence_support_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    source_diversity_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    approved: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    requires_additional_research: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False
    )
    feedback: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now_utc, nullable=False
    )

    session: Mapped[ResearchSession] = relationship(back_populates="iterations")

    def __repr__(self) -> str:
        return (
            f"<ResearchIteration iter={self.iteration_number} "
            f"score={self.overall_quality_score}>"
        )


# ---------------------------------------------------------------------------
# EvaluationResult (Phase 6 benchmark data)
# ---------------------------------------------------------------------------


class EvaluationResult(Base):
    """Benchmark evaluation result for one architecture run on one benchmark question."""

    __tablename__ = "evaluation_results"
    __table_args__ = (
        CheckConstraint(
            "architecture_type IN ('single_agent', 'multi_agent')", name="ck_eval_architecture"
        ),
        Index("ix_evaluation_results_question", "benchmark_question_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = _session_fk()
    benchmark_run_id: Mapped[str] = mapped_column(String(64), nullable=False, default="", index=True)
    benchmark_question_id: Mapped[str] = mapped_column(String(64), nullable=False)
    architecture_type: Mapped[str] = mapped_column(
        String(32), default="multi_agent", nullable=False
    )
    model_name: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    topic_coverage: Mapped[float | None] = mapped_column(Float, nullable=True)
    citation_validity: Mapped[float | None] = mapped_column(Float, nullable=True)
    evidence_support: Mapped[float | None] = mapped_column(Float, nullable=True)
    source_diversity: Mapped[float | None] = mapped_column(Float, nullable=True)
    unsupported_claim_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    execution_time_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    api_calls: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    estimated_cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    metric_provenance: Mapped[dict[str, str]] = mapped_column(JSON, default=dict, nullable=False)
    human_review: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    llm_judge: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    # Full BenchmarkComparisonRecord (metrics incl. counts, domain, demo flag) for reloading
    details: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now_utc, nullable=False
    )

    session: Mapped[ResearchSession] = relationship(back_populates="evaluation_results")

    def __repr__(self) -> str:
        return (
            f"<EvaluationResult q={self.benchmark_question_id!r} "
            f"arch={self.architecture_type!r}>"
        )

"""Aggregate snapshot schemas for a complete (persisted or in-memory) research session.

``ResearchSnapshot`` is the single hand-off format between the workflow, the
database repositories, the exporters, and the UI. It never carries secrets:
``config`` is a dump of ``ResearchConfig`` (which has no credential fields).
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from models.evaluation import ArchitectureType
from models.evidence import AnalysisResult, CriticFeedback, EvidenceRecord
from models.report import ResearchReport
from models.research import (
    AgentExecutionRecord,
    ApiUsageStats,
    OutputLanguage,
    ResearchDepth,
    ResearchPlan,
)
from models.source import AcademicPublicationRecord, SourceRecord


# Written to error_logs when the user ends a run. Such a session is stored as "failed" (it has no
# report), and this text is how the UI tells "stopped by the user" from a real failure.
STOPPED_MESSAGE = "Research stopped by the user before the report was written."


class SessionStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class IterationRecord(BaseModel):
    """Critic assessment captured for one research iteration (heuristic scores)."""

    iteration: int = Field(..., ge=1)
    overall_quality_score: float = Field(default=0.0, ge=0.0, le=100.0)
    topic_coverage_score: float = Field(default=0.0, ge=0.0, le=100.0)
    evidence_support_score: float = Field(default=0.0, ge=0.0, le=100.0)
    source_diversity_score: float = Field(default=0.0, ge=0.0, le=100.0)
    approved: bool = False
    requires_additional_research: bool = False
    feedback: CriticFeedback | None = None


class ResearchSnapshot(BaseModel):
    """Complete, self-contained record of one research session."""

    research_id: str = Field(..., min_length=2)
    query: str = Field(..., min_length=1)
    objective: str | None = None
    depth: ResearchDepth = ResearchDepth.STANDARD
    language: OutputLanguage = OutputLanguage.ENGLISH
    status: SessionStatus = SessionStatus.PENDING
    architecture: ArchitectureType = ArchitectureType.MULTI_AGENT
    llm_provider: str = ""
    model_name: str = ""
    include_academic: bool = True
    is_demo: bool = Field(
        default=False, description="True when mock LLM or mock search providers produced the data."
    )
    config: dict[str, Any] = Field(default_factory=dict)

    plan: ResearchPlan | None = None
    web_sources: list[SourceRecord] = Field(default_factory=list)
    academic_sources: list[AcademicPublicationRecord] = Field(default_factory=list)
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    analysis: AnalysisResult | None = None
    iterations: list[IterationRecord] = Field(default_factory=list)
    quality_assessment: dict[str, Any] = Field(default_factory=dict)
    agent_executions: list[AgentExecutionRecord] = Field(default_factory=list)
    api_usage: ApiUsageStats = Field(default_factory=ApiUsageStats)
    error_logs: list[str] = Field(default_factory=list)
    report: ResearchReport | None = None

    retry_count: int = Field(default=0, ge=0)
    total_duration_sec: float | None = Field(default=None, ge=0.0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None

    @property
    def total_sources(self) -> int:
        return len(self.web_sources) + len(self.academic_sources)

    @property
    def stopped_by_user(self) -> bool:
        return STOPPED_MESSAGE in self.error_logs

    @property
    def can_resume(self) -> bool:
        """An unfinished multi-agent run. "Running" counts only when a continued run was interrupted
        (it then has a plan); the caller checks that the run is not still active."""
        return (
            self.architecture == ArchitectureType.MULTI_AGENT
            and self.report is None
            and (self.status == SessionStatus.FAILED or (self.status == SessionStatus.RUNNING and self.plan is not None))
        )

    @property
    def final_critic_feedback(self) -> CriticFeedback | None:
        for record in reversed(self.iterations):
            if record.feedback is not None:
                return record.feedback
        return None

    @property
    def source_ids(self) -> set[str]:
        return {s.source_id for s in self.web_sources} | {
            p.source_id for p in self.academic_sources
        }

    def evidence_for(self, source_id: str) -> list[EvidenceRecord]:
        return [ev for ev in self.evidence if ev.source_id == source_id]


class ResearchSessionSummary(BaseModel):
    """Lightweight row for research-history listings."""

    research_id: str
    query: str
    objective: str | None = None
    depth: ResearchDepth
    language: OutputLanguage
    status: SessionStatus
    architecture: ArchitectureType = ArchitectureType.MULTI_AGENT
    llm_provider: str = ""
    model_name: str = ""
    is_demo: bool = False
    stopped_by_user: bool = False
    can_resume: bool = False
    report_title: str | None = None
    citations_valid: bool | None = None
    overall_quality_score: float | None = None
    web_source_count: int = 0
    academic_source_count: int = 0
    retry_count: int = 0
    total_tokens: int = 0
    total_duration_sec: float | None = None
    created_at: datetime
    completed_at: datetime | None = None

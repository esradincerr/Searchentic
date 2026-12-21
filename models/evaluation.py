"""Schemas for the academic evaluation comparing System A (single agent) and System B (multi-agent).

Every metric records *how* it was measured (``MetricProvenance``) so automatic,
LLM-as-a-judge and human-reviewed results are never mixed up. Metrics that are
undefined for a run (e.g. citation validity of a report with no citations) are
``None`` rather than a misleading 0.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class ArchitectureType(str, Enum):
    SINGLE_AGENT = "single_agent"
    MULTI_AGENT = "multi_agent"


class MetricProvenance(str, Enum):
    DETERMINISTIC = "deterministic"  # exact computation from stored data
    AUTOMATIC_LEXICAL = "automatic_lexical"  # TF-IDF word-overlap heuristic (no LLM)
    LLM_JUDGE = "llm_judge"  # assessment produced by an LLM
    HUMAN = "human"  # independent human reviewer


# Direction of improvement, used by the paired comparison
HIGHER_IS_BETTER: dict[str, bool] = {
    "topic_coverage": True,
    "citation_validity": True,
    "evidence_support": True,
    "source_diversity": True,
    "unsupported_claim_rate": False,
    "execution_time_seconds": False,
    "api_calls": False,
    "total_tokens": False,
    "estimated_cost_usd": False,
}

METRIC_PROVENANCE: dict[str, MetricProvenance] = {
    "topic_coverage": MetricProvenance.AUTOMATIC_LEXICAL,
    "citation_validity": MetricProvenance.DETERMINISTIC,
    "evidence_support": MetricProvenance.AUTOMATIC_LEXICAL,
    "source_diversity": MetricProvenance.DETERMINISTIC,
    "unsupported_claim_rate": MetricProvenance.AUTOMATIC_LEXICAL,
    "execution_time_seconds": MetricProvenance.DETERMINISTIC,
    "api_calls": MetricProvenance.DETERMINISTIC,
    "total_tokens": MetricProvenance.DETERMINISTIC,
    "estimated_cost_usd": MetricProvenance.DETERMINISTIC,
}


class BenchmarkQuestion(BaseModel):
    """Benchmark question with expected subtopics and a manually reviewable rubric."""

    question_id: str = Field(..., min_length=2)
    domain: str = Field(..., min_length=2)
    question: str = Field(..., min_length=10)
    expected_subtopics: list[str] = Field(..., min_length=3)
    evaluation_criteria: list[str] = Field(..., min_length=3)
    requires_academic_sources: bool = True

    @field_validator("expected_subtopics", "evaluation_criteria")
    @classmethod
    def _non_empty_items(cls, items: list[str]) -> list[str]:
        cleaned = [item.strip() for item in items if item.strip()]
        if len(cleaned) != len(items):
            raise ValueError("Items must be non-empty strings.")
        return cleaned


class EvaluationMetrics(BaseModel):
    """Automatically measured metrics for one benchmark run (see METRIC_PROVENANCE)."""

    topic_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_validity: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_support: float | None = Field(default=None, ge=0.0, le=1.0)
    source_diversity: float | None = Field(default=None, ge=0.0, le=1.0)
    unsupported_claim_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    execution_time_seconds: float = Field(default=0.0, ge=0.0)
    api_calls: int = Field(default=0, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0.0)
    # Descriptive counts that explain the ratios above
    source_count: int = Field(default=0, ge=0)
    academic_source_count: int = Field(default=0, ge=0)
    unique_domain_count: int = Field(default=0, ge=0)
    citation_count: int = Field(default=0, ge=0)
    claim_sentence_count: int = Field(default=0, ge=0)
    report_word_count: int = Field(default=0, ge=0)
    covered_subtopics: list[str] = Field(default_factory=list)
    missing_subtopics: list[str] = Field(default_factory=list)
    metric_provenance: dict[str, MetricProvenance] = Field(
        default_factory=lambda: dict(METRIC_PROVENANCE)
    )


class JudgeAssessment(BaseModel):
    """LLM-as-a-judge rubric scores (1-5). Biased toward the judge model; reported separately."""

    factual_grounding_score: int = Field(..., ge=1, le=5)
    completeness_score: int = Field(..., ge=1, le=5)
    clarity_score: int = Field(..., ge=1, le=5)
    criteria_met: list[bool] = Field(default_factory=list)
    rationale: str = ""


class HumanReviewScore(BaseModel):
    """Independent human reviewer scores on a 1-5 scale."""

    reviewer_name: str = ""
    blind_review: bool = True
    factual_grounding_score: int = Field(default=3, ge=1, le=5)
    completeness_score: int = Field(default=3, ge=1, le=5)
    clarity_score: int = Field(default=3, ge=1, le=5)
    citation_accuracy_score: int = Field(default=3, ge=1, le=5)
    criteria_met: list[bool] = Field(default_factory=list)
    notes: str = ""
    reviewed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class BenchmarkComparisonRecord(BaseModel):
    """Result of running one architecture on one benchmark question."""

    benchmark_run_id: str
    question_id: str
    domain: str
    architecture: ArchitectureType
    provider: str
    model_name: str
    research_id: str
    status: str
    is_demo: bool = False
    metrics: EvaluationMetrics
    llm_judge: JudgeAssessment | None = None
    human_review: HumanReviewScore | None = None
    evaluation_id: int | None = None
    executed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

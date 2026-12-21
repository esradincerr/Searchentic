"""Evidence, analysis, and critic assessment schemas."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class ClaimCategory(str, Enum):
    DIRECTLY_SUPPORTED = "directly_supported"
    INTERPRETATION = "interpretation"
    INFERENCE = "inference"
    CONTRADICTORY = "contradictory"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class EvidenceRecord(BaseModel):
    """Single extracted piece of evidence tied to a registered source."""

    evidence_id: str = Field(..., min_length=2)
    source_id: str = Field(..., min_length=2)
    subtopic: str = Field(..., min_length=1)
    excerpt: str = Field(..., min_length=1)
    relevance_note: str = ""
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class ClaimRecord(BaseModel):
    """Analytical claim explicitly linked to registered source IDs and epistemic status."""

    claim_text: str = Field(..., min_length=3)
    subtopic: str = Field(..., min_length=1)
    category: ClaimCategory
    supporting_source_ids: list[str] = Field(default_factory=list)
    notes: str = ""


class SubtopicAnalysis(BaseModel):
    """Synthesized findings for a single research subtopic."""

    subtopic: str = Field(..., min_length=1)
    synthesis: str = Field(..., min_length=1)
    supporting_source_ids: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


class ContradictionRecord(BaseModel):
    """Explicit contradiction detected across retrieved sources."""

    topic: str = Field(..., min_length=1)
    viewpoint_a: str = Field(..., min_length=1)
    source_ids_a: list[str] = Field(default_factory=list)
    viewpoint_b: str = Field(..., min_length=1)
    source_ids_b: list[str] = Field(default_factory=list)
    explanation: str = ""


class AnalysisResult(BaseModel):
    """Structured synthesis produced by the Analysis Agent."""

    overall_synthesis: str = Field(..., min_length=5)
    subtopic_analyses: list[SubtopicAnalysis] = Field(default_factory=list)
    common_findings: list[str] = Field(default_factory=list)
    comparative_viewpoints: list[str] = Field(default_factory=list)
    contradictions: list[ContradictionRecord] = Field(default_factory=list)
    advantages: list[str] = Field(default_factory=list)
    disadvantages: list[str] = Field(default_factory=list)
    risks_and_limitations: list[str] = Field(default_factory=list)
    claims: list[ClaimRecord] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)


class CriticFeedback(BaseModel):
    """Structured quality critique and refinement decision from the Critic Agent."""

    approved: bool
    overall_quality_score: float = Field(..., ge=0.0, le=100.0)
    topic_coverage_score: float = Field(..., ge=0.0, le=100.0)
    evidence_support_score: float = Field(..., ge=0.0, le=100.0)
    source_diversity_score: float = Field(..., ge=0.0, le=100.0)
    missing_subtopics: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    identified_contradictions: list[str] = Field(default_factory=list)
    recommended_improvements: list[str] = Field(default_factory=list)
    additional_web_queries: list[str] = Field(default_factory=list)
    additional_academic_queries: list[str] = Field(default_factory=list)
    requires_additional_research: bool = False
    is_heuristic: bool = True
    rationale: str = ""

"""Report output, bibliography, and deterministic citation validation schemas."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field

from models.research import OutputLanguage


class ReportSection(BaseModel):
    """Individual section in a generated research report."""

    heading: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    cited_source_ids: list[str] = Field(default_factory=list)


class BibliographyEntry(BaseModel):
    """Numbered reference entry backed by a verified SourceRegistry record."""

    citation_number: int = Field(..., ge=1)
    source_id: str = Field(..., min_length=2)
    title: str = Field(..., min_length=1)
    url: str = Field(..., min_length=4)
    authors: list[str] = Field(default_factory=list)
    published_date: str | None = None
    source_type: str = "web"
    access_level: str | None = None


class CitationValidationResult(BaseModel):
    """Deterministic structural validation report for inline [n] citations."""

    is_valid: bool
    cited_numbers: list[int] = Field(default_factory=list)
    invalid_citation_numbers: list[int] = Field(default_factory=list)
    unreferenced_bibliography_numbers: list[int] = Field(default_factory=list)
    missing_source_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ResearchReport(BaseModel):
    """Complete structured research report produced by the Writer Agent."""

    research_id: str = Field(..., min_length=2)
    title: str = Field(..., min_length=2)
    executive_summary: str = Field(..., min_length=5)
    sections: list[ReportSection] = Field(default_factory=list)
    key_findings: list[str] = Field(default_factory=list)
    contradictory_findings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    bibliography: list[BibliographyEntry] = Field(default_factory=list)
    markdown_content: str = ""
    language: OutputLanguage = OutputLanguage.ENGLISH
    citation_validation: CitationValidationResult | None = None
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

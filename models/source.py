"""Source and academic publication schemas with strict provenance metadata."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from urllib.parse import urlparse, urlunparse

from pydantic import BaseModel, Field, field_validator


class SourceType(str, Enum):
    WEB = "web"
    NEWS = "news"
    DOCUMENTATION = "documentation"
    GOVERNMENT = "government"
    ACADEMIC_WEB = "academic_web"
    ACADEMIC_PAPER = "academic_paper"
    PREPRINT = "preprint"
    UNKNOWN = "unknown"


class AccessLevel(str, Enum):
    ABSTRACT = "abstract"
    FULL_TEXT = "full_text"


def normalize_url(url: str) -> str:
    """Normalize a URL conservatively without collapsing distinct paths or queries."""
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parsed.path.rstrip("/") or ""
    return urlunparse((scheme, netloc, path, "", parsed.query, ""))


def normalize_doi(doi: str | None) -> str | None:
    """Normalize a DOI string to lowercase bare identifier form (e.g., 10.1000/xyz)."""
    if not doi:
        return None
    cleaned = doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    cleaned = cleaned.strip()
    return cleaned or None


class SourceRecord(BaseModel):
    """Normalized source metadata collected by the Web Research Agent or registry."""

    source_id: str = Field(..., min_length=2)
    title: str = Field(..., min_length=1)
    url: str = Field(..., min_length=4)
    normalized_url: str = ""
    domain: str = ""
    author: str | None = None
    published_date: str | None = None
    retrieved_content: str = ""
    relevant_evidence: str = ""
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)
    source_type: SourceType = SourceType.WEB
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("url")
    @classmethod
    def _validate_http_url(cls, value: str) -> str:
        cleaned = value.strip()
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"Invalid HTTP/HTTPS URL: {value!r}")
        return cleaned

    def model_post_init(self, __context: object) -> None:
        if not self.normalized_url:
            self.normalized_url = normalize_url(self.url)
        if not self.domain:
            netloc = urlparse(self.url).netloc.lower()
            self.domain = netloc[4:] if netloc.startswith("www.") else netloc


class AcademicPublicationRecord(BaseModel):
    """Structured metadata for an academic publication from arXiv or OpenAlex."""

    source_id: str = Field(..., min_length=2)
    paper_title: str = Field(..., min_length=1)
    authors: list[str] = Field(default_factory=list)
    publication_year: int | None = Field(default=None, ge=1800, le=2100)
    abstract: str = ""
    doi: str | None = None
    paper_url: str = Field(..., min_length=4)
    pdf_url: str | None = None
    relevant_findings: str = ""
    access_level: AccessLevel = AccessLevel.ABSTRACT
    provider: str = "arxiv"
    venue: str | None = None
    is_preprint: bool = True
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("doi", mode="before")
    @classmethod
    def _normalize_doi_field(cls, value: str | None) -> str | None:
        return normalize_doi(value)

    @field_validator("paper_url")
    @classmethod
    def _validate_paper_url(cls, value: str) -> str:
        cleaned = value.strip()
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"Invalid paper URL: {value!r}")
        return cleaned

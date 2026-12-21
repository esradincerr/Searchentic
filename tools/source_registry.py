"""Centralized Source Registry for deterministic ID assignment and deduplication."""

from __future__ import annotations

from typing import Iterable
from urllib.parse import urlparse

from models.evidence import EvidenceRecord
from models.report import BibliographyEntry
from models.source import (
    AcademicPublicationRecord,
    AccessLevel,
    SourceRecord,
    SourceType,
    normalize_doi,
    normalize_url,
)


class SourceRegistry:
    """Maintains unique, deduplicated web and academic sources plus linked evidence."""

    def __init__(self) -> None:
        self._web_sources: dict[str, SourceRecord] = {}
        self._academic_sources: dict[str, AcademicPublicationRecord] = {}
        self._evidence: list[EvidenceRecord] = []
        self._url_index: dict[str, str] = {}
        self._doi_index: dict[str, str] = {}
        self._title_year_index: dict[tuple[str, int | None], str] = {}
        self._web_counter = 0
        self._acad_counter = 0
        self._evidence_counter = 0

    @classmethod
    def from_records(
        cls,
        web_sources: Iterable[SourceRecord] = (),
        academic_sources: Iterable[AcademicPublicationRecord] = (),
        evidence: Iterable[EvidenceRecord] = (),
    ) -> "SourceRegistry":
        """Reconstruct a SourceRegistry from existing state collections."""
        registry = cls()
        for src in web_sources:
            registry._insert_existing_web(src)
        for paper in academic_sources:
            registry._insert_existing_academic(paper)
        for ev in evidence:
            if registry.has_source(ev.source_id):
                registry._evidence.append(ev)
        return registry

    def _insert_existing_web(self, src: SourceRecord) -> None:
        norm = src.normalized_url or normalize_url(src.url)
        if src.source_id in self._web_sources or norm in self._url_index:
            return
        self._web_sources[src.source_id] = src
        self._url_index[norm] = src.source_id
        self._sync_counter(src.source_id, prefix="WEB-")

    def _insert_existing_academic(self, paper: AcademicPublicationRecord) -> None:
        norm_url = normalize_url(paper.paper_url)
        norm_doi = normalize_doi(paper.doi)
        title_key = (paper.paper_title.strip().lower(), paper.publication_year)
        if (
            paper.source_id in self._academic_sources
            or norm_url in self._url_index
            or (norm_doi and norm_doi in self._doi_index)
            or title_key in self._title_year_index
        ):
            return
        self._academic_sources[paper.source_id] = paper
        self._url_index[norm_url] = paper.source_id
        if norm_doi:
            self._doi_index[norm_doi] = paper.source_id
        self._title_year_index[title_key] = paper.source_id
        self._sync_counter(paper.source_id, prefix="ACAD-")

    def _sync_counter(self, source_id: str, prefix: str) -> None:
        if source_id.startswith(prefix):
            suffix = source_id[len(prefix) :]
            if suffix.isdigit():
                num = int(suffix)
                if prefix == "WEB-":
                    self._web_counter = max(self._web_counter, num)
                elif prefix == "ACAD-":
                    self._acad_counter = max(self._acad_counter, num)

    def _next_web_id(self) -> str:
        self._web_counter += 1
        return f"WEB-{self._web_counter:03d}"

    def _next_academic_id(self) -> str:
        self._acad_counter += 1
        return f"ACAD-{self._acad_counter:03d}"

    def _next_evidence_id(self, source_id: str) -> str:
        self._evidence_counter += 1
        existing_for_source = sum(1 for ev in self._evidence if ev.source_id == source_id) + 1
        return f"EV-{source_id}-{existing_for_source:02d}"

    def register_web_source(
        self,
        title: str,
        url: str,
        retrieved_content: str,
        relevant_evidence: str = "",
        relevance_score: float = 0.0,
        author: str | None = None,
        published_date: str | None = None,
        source_type: SourceType = SourceType.WEB,
    ) -> tuple[SourceRecord, bool]:
        """Register a web source if its normalized URL is new; return (record, was_added)."""
        norm_url = normalize_url(url)
        existing_id = self._url_index.get(norm_url)
        if existing_id and existing_id in self._web_sources:
            return self._web_sources[existing_id], False

        source_id = self._next_web_id()
        record = SourceRecord(
            source_id=source_id,
            title=title.strip(),
            url=url.strip(),
            normalized_url=norm_url,
            author=author.strip() if author else None,
            published_date=published_date.strip() if published_date else None,
            retrieved_content=retrieved_content,
            relevant_evidence=relevant_evidence,
            relevance_score=max(0.0, min(1.0, relevance_score)),
            source_type=source_type,
        )
        self._web_sources[source_id] = record
        self._url_index[norm_url] = source_id
        return record, True

    def register_academic_source(
        self,
        paper_title: str,
        paper_url: str,
        authors: list[str] | None = None,
        publication_year: int | None = None,
        abstract: str = "",
        doi: str | None = None,
        pdf_url: str | None = None,
        relevant_findings: str = "",
        access_level: AccessLevel = AccessLevel.ABSTRACT,
        provider: str = "arxiv",
        venue: str | None = None,
        is_preprint: bool = True,
        relevance_score: float = 0.0,
    ) -> tuple[AcademicPublicationRecord, bool]:
        """Register an academic publication deduplicated by DOI, URL, or (title, year)."""
        norm_url = normalize_url(paper_url)
        norm_doi = normalize_doi(doi)
        title_key = (paper_title.strip().lower(), publication_year)

        existing_id = (
            (self._doi_index.get(norm_doi) if norm_doi else None)
            or self._url_index.get(norm_url)
            or self._title_year_index.get(title_key)
        )
        if existing_id and existing_id in self._academic_sources:
            return self._academic_sources[existing_id], False

        source_id = self._next_academic_id()
        record = AcademicPublicationRecord(
            source_id=source_id,
            paper_title=paper_title.strip(),
            authors=authors or [],
            publication_year=publication_year,
            abstract=abstract,
            doi=norm_doi,
            paper_url=paper_url.strip(),
            pdf_url=pdf_url.strip() if pdf_url else None,
            relevant_findings=relevant_findings,
            access_level=access_level,
            provider=provider,
            venue=venue,
            is_preprint=is_preprint,
            relevance_score=max(0.0, min(1.0, relevance_score)),
        )
        self._academic_sources[source_id] = record
        self._url_index[norm_url] = source_id
        if norm_doi:
            self._doi_index[norm_doi] = source_id
        self._title_year_index[title_key] = source_id
        return record, True

    def register_evidence(
        self,
        source_id: str,
        subtopic: str,
        excerpt: str,
        relevance_note: str = "",
        confidence: float = 0.7,
    ) -> EvidenceRecord:
        """Attach an evidence excerpt to an already-registered source ID."""
        if not self.has_source(source_id):
            raise KeyError(f"Cannot attach evidence to unregistered source_id={source_id!r}.")
        record = EvidenceRecord(
            evidence_id=self._next_evidence_id(source_id),
            source_id=source_id,
            subtopic=subtopic.strip(),
            excerpt=excerpt.strip(),
            relevance_note=relevance_note.strip(),
            confidence=max(0.0, min(1.0, confidence)),
        )
        self._evidence.append(record)
        return record

    def has_source(self, source_id: str) -> bool:
        return source_id in self._web_sources or source_id in self._academic_sources

    def get_source(self, source_id: str) -> SourceRecord | AcademicPublicationRecord | None:
        return self._web_sources.get(source_id) or self._academic_sources.get(source_id)

    def all_source_ids(self) -> set[str]:
        return set(self._web_sources.keys()) | set(self._academic_sources.keys())

    @property
    def web_sources(self) -> list[SourceRecord]:
        return list(self._web_sources.values())

    @property
    def academic_sources(self) -> list[AcademicPublicationRecord]:
        return list(self._academic_sources.values())

    @property
    def evidence(self) -> list[EvidenceRecord]:
        return list(self._evidence)

    def total_sources(self) -> int:
        return len(self._web_sources) + len(self._academic_sources)

    def unique_domains(self) -> set[str]:
        domains: set[str] = {src.domain for src in self._web_sources.values() if src.domain}
        for paper in self._academic_sources.values():
            host = urlparse(paper.paper_url).netloc.lower()
            if host:
                domains.add(host[4:] if host.startswith("www.") else host)
        return domains

    def to_bibliography(self, source_ids: Iterable[str] | None = None) -> list[BibliographyEntry]:
        """Build a deterministic numbered bibliography for selected or all registered sources."""
        if source_ids is None:
            ordered_ids = list(self._web_sources.keys()) + list(self._academic_sources.keys())
        else:
            seen: set[str] = set()
            ordered_ids = []
            for sid in source_ids:
                if sid not in seen and self.has_source(sid):
                    seen.add(sid)
                    ordered_ids.append(sid)

        entries: list[BibliographyEntry] = []
        for idx, sid in enumerate(ordered_ids, start=1):
            if sid in self._web_sources:
                src = self._web_sources[sid]
                entries.append(
                    BibliographyEntry(
                        citation_number=idx,
                        source_id=src.source_id,
                        title=src.title,
                        url=src.url,
                        authors=[src.author] if src.author else [],
                        published_date=src.published_date,
                        source_type=src.source_type.value,
                    )
                )
            else:
                paper = self._academic_sources[sid]
                entries.append(
                    BibliographyEntry(
                        citation_number=idx,
                        source_id=paper.source_id,
                        title=paper.paper_title,
                        url=paper.paper_url,
                        authors=paper.authors,
                        published_date=str(paper.publication_year) if paper.publication_year else None,
                        source_type="preprint" if paper.is_preprint else "academic_paper",
                        access_level=paper.access_level.value,
                    )
                )
        return entries

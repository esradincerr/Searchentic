"""Deterministic source metadata, deduplication, and analysis-grounding validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from models.evidence import AnalysisResult, EvidenceRecord
from models.source import AcademicPublicationRecord, SourceRecord, normalize_doi, normalize_url
from tools.source_registry import SourceRegistry
from tools.text_similarity import best_match_scores, pairwise_near_duplicates

# Lexical (TF-IDF cosine) thresholds; see tools/text_similarity.py (SENG 481 Week 6)
NEAR_DUPLICATE_THRESHOLD = 0.9
SUBTOPIC_COVERAGE_THRESHOLD = 0.1


@dataclass
class SourceValidationReport:
    """Result of deterministic source metadata and grounding checks."""

    is_valid: bool
    total_sources: int
    web_source_count: int
    academic_source_count: int
    unique_domain_count: int
    duplicate_urls: list[str] = field(default_factory=list)
    duplicate_dois: list[str] = field(default_factory=list)
    missing_metadata_warnings: list[str] = field(default_factory=list)
    unregistered_evidence_source_ids: list[str] = field(default_factory=list)
    unregistered_claim_source_ids: list[str] = field(default_factory=list)
    unlinked_claims: list[str] = field(default_factory=list)
    # Lexical similarity signals (word overlap, not meaning)
    near_duplicate_sources: list[tuple[str, str, float]] = field(default_factory=list)
    subtopic_coverage: dict[str, float] = field(default_factory=dict)
    lexically_uncovered_subtopics: list[str] = field(default_factory=list)


class SourceValidator:
    """Performs deterministic checks on sources, DOIs, metadata, and claim grounding."""

    def validate(
        self,
        web_sources: Iterable[SourceRecord],
        academic_sources: Iterable[AcademicPublicationRecord],
        evidence_records: Iterable[EvidenceRecord] = (),
        analysis: AnalysisResult | None = None,
        subtopics: Iterable[str] = (),
    ) -> SourceValidationReport:
        web_list = list(web_sources)
        acad_list = list(academic_sources)
        ev_list = list(evidence_records)

        registry = SourceRegistry.from_records(
            web_sources=web_list,
            academic_sources=acad_list,
            evidence=ev_list,
        )
        valid_ids = registry.all_source_ids()

        seen_urls: set[str] = set()
        duplicate_urls: list[str] = []
        missing_warnings: list[str] = []

        for src in web_list:
            norm = normalize_url(src.url)
            if norm in seen_urls:
                duplicate_urls.append(norm)
            seen_urls.add(norm)
            if not src.retrieved_content.strip() and not src.relevant_evidence.strip():
                missing_warnings.append(f"{src.source_id}: empty retrieved content.")

        seen_dois: set[str] = set()
        duplicate_dois: list[str] = []
        for paper in acad_list:
            norm_url = normalize_url(paper.paper_url)
            if norm_url in seen_urls:
                duplicate_urls.append(norm_url)
            seen_urls.add(norm_url)

            doi = normalize_doi(paper.doi)
            if doi:
                if doi in seen_dois:
                    duplicate_dois.append(doi)
                seen_dois.add(doi)
            if not paper.abstract.strip():
                missing_warnings.append(f"{paper.source_id}: missing abstract text.")
            if not paper.authors:
                missing_warnings.append(f"{paper.source_id}: authors list is empty.")

        unregistered_ev_ids: list[str] = []
        for ev in ev_list:
            if ev.source_id not in valid_ids and ev.source_id not in unregistered_ev_ids:
                unregistered_ev_ids.append(ev.source_id)

        unregistered_claim_ids: list[str] = []
        unlinked_claims: list[str] = []
        if analysis is not None:
            for claim in analysis.claims:
                if not claim.supporting_source_ids and claim.category.value != "insufficient_evidence":
                    unlinked_claims.append(claim.claim_text)
                for sid in claim.supporting_source_ids:
                    if sid not in valid_ids and sid not in unregistered_claim_ids:
                        unregistered_claim_ids.append(sid)

        # Near-duplicate content at different URLs (e.g. syndicated articles) is reported,
        # not merged: distinct URLs may still be distinct sources.
        source_texts = {src.source_id: f"{src.title} {src.retrieved_content}" for src in web_list}
        source_texts.update({p.source_id: f"{p.paper_title} {p.abstract}" for p in acad_list})
        near_duplicates = pairwise_near_duplicates(source_texts, NEAR_DUPLICATE_THRESHOLD)

        # Lexical coverage: best TF-IDF cosine between each planned subtopic and the
        # collected evidence/source text.
        subtopic_list = [s for s in subtopics if s.strip()]
        corpus = [ev.excerpt for ev in ev_list] + list(source_texts.values())
        coverage_scores = best_match_scores(subtopic_list, corpus)
        subtopic_coverage = dict(zip(subtopic_list, coverage_scores, strict=True))
        uncovered = [s for s, score in subtopic_coverage.items() if score < SUBTOPIC_COVERAGE_THRESHOLD]

        is_valid = (
            len(duplicate_urls) == 0
            and len(duplicate_dois) == 0
            and len(unregistered_ev_ids) == 0
            and len(unregistered_claim_ids) == 0
        )
        return SourceValidationReport(
            is_valid=is_valid,
            total_sources=len(web_list) + len(acad_list),
            web_source_count=len(web_list),
            academic_source_count=len(acad_list),
            unique_domain_count=len(registry.unique_domains()),
            duplicate_urls=duplicate_urls,
            duplicate_dois=duplicate_dois,
            missing_metadata_warnings=missing_warnings,
            unregistered_evidence_source_ids=unregistered_ev_ids,
            unregistered_claim_source_ids=unregistered_claim_ids,
            unlinked_claims=unlinked_claims,
            near_duplicate_sources=near_duplicates,
            subtopic_coverage=subtopic_coverage,
            lexically_uncovered_subtopics=uncovered,
        )

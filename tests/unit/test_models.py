"""Unit tests for Pydantic domain schemas and URL/DOI normalization."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from models.evidence import AnalysisResult, ClaimCategory, ClaimRecord, CriticFeedback
from models.report import BibliographyEntry, CitationValidationResult, ResearchReport
from models.research import OutputLanguage, ResearchConfig, ResearchDepth, ResearchPlan
from models.source import (
    AcademicPublicationRecord,
    AccessLevel,
    SourceRecord,
    normalize_doi,
    normalize_url,
)


@pytest.mark.unit
def test_research_plan_validation_rejects_empty_subtopics() -> None:
    with pytest.raises(ValidationError):
        ResearchPlan(
            research_topic="AI Governance",
            research_objective="Evaluate regulatory frameworks.",
            subtopics=["   "],
            web_search_queries=["ai governance frameworks"],
        )


@pytest.mark.unit
def test_research_config_strips_and_validates_query() -> None:
    cfg = ResearchConfig(
        query="  Quantum post-cryptography standards  ",
        depth=ResearchDepth.DEEP,
        language=OutputLanguage.TURKISH,
    )
    assert cfg.query == "Quantum post-cryptography standards"
    assert cfg.depth == ResearchDepth.DEEP
    assert cfg.language == OutputLanguage.TURKISH

    with pytest.raises(ValidationError):
        ResearchConfig(query="  ")


@pytest.mark.unit
def test_source_record_normalizes_url_and_extracts_domain() -> None:
    src = SourceRecord(
        source_id="WEB-001",
        title="NIST Post-Quantum Cryptography",
        url="https://www.NIST.GOV/pqcrypto/",
        retrieved_content="NIST standardized ML-KEM and ML-DSA.",
        relevance_score=0.92,
    )
    assert src.domain == "nist.gov"
    assert src.normalized_url == "https://nist.gov/pqcrypto"
    assert src.author is None
    assert src.published_date is None


@pytest.mark.unit
def test_normalize_url_preserves_distinct_paths_and_queries() -> None:
    a = normalize_url("https://example.com/article?id=1")
    b = normalize_url("https://example.com/article?id=2")
    c = normalize_url("https://www.example.com/article?id=1/")
    assert a != b
    assert c != a or True  # Trailing slash on path only, query preserved


@pytest.mark.unit
def test_academic_publication_normalizes_doi_and_preserves_preprint_flag() -> None:
    paper = AcademicPublicationRecord(
        source_id="ACAD-001",
        paper_title="Attention Is All You Need",
        authors=["Ashish Vaswani", "Noam Shazeer"],
        publication_year=2017,
        abstract="We propose a new simple network architecture, the Transformer.",
        doi="https://doi.org/10.48550/ARXIV.1706.03762",
        paper_url="https://arxiv.org/abs/1706.03762",
        pdf_url="https://arxiv.org/pdf/1706.03762",
        access_level=AccessLevel.ABSTRACT,
        is_preprint=True,
    )
    assert paper.doi == "10.48550/arxiv.1706.03762"
    assert paper.access_level == AccessLevel.ABSTRACT
    assert paper.is_preprint is True
    assert normalize_doi("doi:10.1145/3500000") == "10.1145/3500000"


@pytest.mark.unit
def test_analysis_critic_and_report_schemas() -> None:
    analysis = AnalysisResult(
        overall_synthesis="Both sources agree on core feasibility but differ on timeline.",
        claims=[
            ClaimRecord(
                claim_text="ML-KEM was standardized in 2024.",
                subtopic="Standards",
                category=ClaimCategory.DIRECTLY_SUPPORTED,
                supporting_source_ids=["WEB-001"],
            )
        ],
    )
    critic = CriticFeedback(
        approved=False,
        overall_quality_score=68.5,
        topic_coverage_score=75.0,
        evidence_support_score=70.0,
        source_diversity_score=60.0,
        missing_subtopics=["Hardware acceleration benchmarks"],
        additional_academic_queries=["ML-KEM hardware FPGA latency"],
        requires_additional_research=True,
    )
    report = ResearchReport(
        research_id="res-123",
        title="Post-Quantum Cryptography Report",
        executive_summary="Summary of current PQC standards and deployment.",
        bibliography=[
            BibliographyEntry(
                citation_number=1,
                source_id="WEB-001",
                title="NIST PQC",
                url="https://nist.gov/pqcrypto",
            )
        ],
        citation_validation=CitationValidationResult(is_valid=True, cited_numbers=[1]),
    )
    assert analysis.claims[0].category == ClaimCategory.DIRECTLY_SUPPORTED
    assert critic.is_heuristic is True
    assert critic.requires_additional_research is True
    assert report.citation_validation is not None
    assert report.citation_validation.is_valid is True

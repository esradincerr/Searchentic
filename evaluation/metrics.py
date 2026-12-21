"""Automatic benchmark metrics computed from a stored ResearchSnapshot (no LLM involved).

Course connections (SENG 481):
  * citation_validity      - a *precision* (Week 5): valid citations / all citations made
  * topic_coverage         - a *recall* (Week 5): expected subtopics found / expected subtopics,
                             matched with TF-IDF cosine similarity (Week 6)
  * evidence_support       - share of cited claim sentences that share vocabulary with the
                             sources they cite (TF-IDF cosine, Week 6)
  * unsupported_claim_rate - share of claim sentences with no valid citation or no lexical
                             support in the cited sources
  * source_diversity       - normalized Shannon entropy of the source domains; entropy is the
                             quantity behind cross-entropy (Week 2)

Lexical metrics measure word overlap, not truth. They are labelled
``automatic_lexical`` and must be read together with human review.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

from models.evaluation import BenchmarkQuestion, EvaluationMetrics
from models.session import ResearchSnapshot
from models.source import normalize_url
from tools.citation_validator import extract_inline_citation_numbers
from tools.text_similarity import TfidfVectorizer, cosine_similarity

QUESTIONS_PATH = Path(__file__).resolve().parent / "benchmark_questions.json"

# Thresholds (documented in docs/EVALUATION_METHODOLOGY.md)
COVERAGE_THRESHOLD = 0.15  # subtopic counts as covered when a report paragraph reaches this cosine
EVIDENCE_SUPPORT_THRESHOLD = 0.10  # a cited sentence is lexically supported at or above this cosine
CLAIM_MIN_WORDS = 8  # shorter sentences (headings, fragments) are not treated as claims

# Sections whose sentences are not factual claims about the topic
_NON_CLAIM_SECTION_KEYWORDS = (
    "limitation", "methodology", "method", "reference", "sınırlama", "yöntem", "kaynakça",
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ0-9\[(\"'])")


def load_questions(path: Path = QUESTIONS_PATH) -> list[BenchmarkQuestion]:
    """Load and validate the benchmark question set."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = [BenchmarkQuestion.model_validate(item) for item in data["questions"]]
    ids = [q.question_id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("Benchmark question IDs must be unique.")
    return questions


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def split_sentences(text: str) -> list[str]:
    """Split Markdown text into sentences (bullets and line breaks also end a sentence)."""
    sentences: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip()
        if not line or line.startswith("#"):
            continue
        sentences.extend(part.strip() for part in _SENTENCE_SPLIT.split(line) if part.strip())
    return sentences


def _strip_citations(text: str) -> str:
    return re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", " ", text)


def _report_sections(snapshot: ResearchSnapshot) -> list[tuple[str, str]]:
    """(heading, text) pairs of the report body: executive summary + sections, no references."""
    report = snapshot.report
    if report is None:
        return []
    sections = [("Executive Summary", report.executive_summary)]
    for section in report.sections:
        heading = section.heading.strip()
        if heading.lower() in {"references", "kaynakça", "title", "executive summary", "yönetici özeti"}:
            continue
        sections.append((heading, section.content))
    return sections


def _source_texts(snapshot: ResearchSnapshot) -> dict[str, str]:
    texts = {
        s.source_id: f"{s.title} {s.relevant_evidence} {s.retrieved_content}" for s in snapshot.web_sources
    }
    texts.update(
        {p.source_id: f"{p.paper_title} {p.relevant_findings} {p.abstract}" for p in snapshot.academic_sources}
    )
    for ev in snapshot.evidence:
        if ev.source_id in texts:
            texts[ev.source_id] += f" {ev.excerpt}"
    return texts


def _valid_citation_map(snapshot: ResearchSnapshot) -> dict[int, str]:
    """citation number -> source_id, only for entries backed by a stored source with the same URL."""
    stored_urls = {s.source_id: s.url for s in snapshot.web_sources}
    stored_urls.update({p.source_id: p.paper_url for p in snapshot.academic_sources})
    valid: dict[int, str] = {}
    for entry in snapshot.report.bibliography if snapshot.report else []:
        url = stored_urls.get(entry.source_id)
        if url is not None and normalize_url(url) == normalize_url(entry.url):
            valid[entry.citation_number] = entry.source_id
    return valid


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def citation_validity(snapshot: ResearchSnapshot) -> tuple[float | None, int]:
    """Precision of citations: valid [n] citations / all [n] citations (per sentence)."""
    valid = _valid_citation_map(snapshot)
    total = correct = 0
    for _, text in _report_sections(snapshot):
        for sentence in split_sentences(text):
            for number in extract_inline_citation_numbers(sentence):
                total += 1
                correct += number in valid
    return (correct / total if total else None), total


def topic_coverage(snapshot: ResearchSnapshot, question: BenchmarkQuestion) -> tuple[float | None, list[str], list[str]]:
    """Recall over expected subtopics using TF-IDF cosine against report paragraphs."""
    paragraphs = [
        _strip_citations(p)
        for heading, text in _report_sections(snapshot)
        for p in [heading + " " + text, *re.split(r"\n\s*\n", text)]
        if p.strip()
    ]
    if not paragraphs:
        return 0.0 if snapshot.report is None else None, [], list(question.expected_subtopics)
    vectorizer = TfidfVectorizer().fit([*paragraphs, *question.expected_subtopics])
    paragraph_vectors = [vectorizer.transform(p) for p in paragraphs]
    covered, missing = [], []
    for subtopic in question.expected_subtopics:
        vector = vectorizer.transform(subtopic)
        best = max((cosine_similarity(vector, pv) for pv in paragraph_vectors), default=0.0)
        (covered if best >= COVERAGE_THRESHOLD else missing).append(subtopic)
    return len(covered) / len(question.expected_subtopics), covered, missing


def claim_support(snapshot: ResearchSnapshot) -> tuple[float | None, float | None, int]:
    """(evidence_support, unsupported_claim_rate, number_of_claim_sentences)."""
    claims: list[str] = []
    for heading, text in _report_sections(snapshot):
        if any(keyword in heading.lower() for keyword in _NON_CLAIM_SECTION_KEYWORDS):
            continue
        claims.extend(
            s for s in split_sentences(text) if len(_strip_citations(s).split()) >= CLAIM_MIN_WORDS
        )
    if not claims:
        return None, None, 0

    valid = _valid_citation_map(snapshot)
    sources = _source_texts(snapshot)
    vectorizer = TfidfVectorizer().fit([*(_strip_citations(c) for c in claims), *sources.values()])
    source_vectors = {sid: vectorizer.transform(text) for sid, text in sources.items()}

    cited = supported = unsupported = 0
    for claim in claims:
        cited_ids = [valid[n] for n in extract_inline_citation_numbers(claim) if n in valid]
        if not cited_ids:
            unsupported += 1
            continue
        cited += 1
        claim_vector = vectorizer.transform(_strip_citations(claim))
        best = max(cosine_similarity(claim_vector, source_vectors[sid]) for sid in cited_ids)
        if best >= EVIDENCE_SUPPORT_THRESHOLD:
            supported += 1
        else:
            unsupported += 1
    evidence_support = supported / cited if cited else None
    return evidence_support, unsupported / len(claims), len(claims)


def _source_domain(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def source_diversity(snapshot: ResearchSnapshot) -> tuple[float | None, int]:
    """Normalized Shannon entropy H(domains) / log(N): 1 = every source from a different domain."""
    domains = [s.domain or _source_domain(s.url) for s in snapshot.web_sources]
    domains += [_source_domain(p.paper_url) for p in snapshot.academic_sources]
    n = len(domains)
    if n == 0:
        return None, 0
    counts = Counter(domains)
    if n == 1:
        return 0.0, 1
    entropy = -sum((c / n) * math.log(c / n) for c in counts.values())
    return round(entropy / math.log(n), 6), len(counts)


def evaluate_snapshot(snapshot: ResearchSnapshot, question: BenchmarkQuestion) -> EvaluationMetrics:
    """Compute all automatic metrics for one benchmark run."""
    validity, citation_count = citation_validity(snapshot)
    coverage, covered, missing = topic_coverage(snapshot, question)
    support, unsupported_rate, claim_count = claim_support(snapshot)
    diversity, unique_domains = source_diversity(snapshot)
    usage = snapshot.api_usage
    words = sum(len(_strip_citations(text).split()) for _, text in _report_sections(snapshot))
    return EvaluationMetrics(
        topic_coverage=coverage,
        citation_validity=validity,
        evidence_support=support,
        source_diversity=diversity,
        unsupported_claim_rate=unsupported_rate,
        execution_time_seconds=snapshot.total_duration_sec or 0.0,
        api_calls=usage.total_api_calls,
        total_tokens=usage.total_tokens or None,
        estimated_cost_usd=usage.estimated_cost_usd,
        source_count=snapshot.total_sources,
        academic_source_count=len(snapshot.academic_sources),
        unique_domain_count=unique_domains,
        citation_count=citation_count,
        claim_sentence_count=claim_count,
        report_word_count=words,
        covered_subtopics=covered,
        missing_subtopics=missing,
    )

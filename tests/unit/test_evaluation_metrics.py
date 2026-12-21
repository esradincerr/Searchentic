"""Unit tests for benchmark questions, automatic metrics, and comparison statistics."""

from __future__ import annotations

import math

import pytest

from evaluation.comparison import compare, sign_test_p_value, to_markdown
from evaluation.metrics import (
    citation_validity,
    claim_support,
    evaluate_snapshot,
    load_questions,
    source_diversity,
    split_sentences,
    topic_coverage,
)
from models.evaluation import (
    ArchitectureType,
    BenchmarkComparisonRecord,
    BenchmarkQuestion,
    EvaluationMetrics,
    HumanReviewScore,
    MetricProvenance,
)
from models.report import ReportSection
from models.source import SourceRecord

pytestmark = pytest.mark.unit

QUESTION = BenchmarkQuestion(
    question_id="QT",
    domain="energy",
    question="What limits solid-state battery commercialization?",
    expected_subtopics=["pilot production lines timeline", "dendrite suppression in electrolytes", "recycling economics"],
    evaluation_criteria=["a", "b", "c"],
)


def test_benchmark_question_set_is_valid_and_diverse() -> None:
    questions = load_questions()
    assert len(questions) >= 10
    assert len({q.domain for q in questions}) >= 8
    assert len({q.question_id for q in questions}) == len(questions)
    for q in questions:
        assert len(q.expected_subtopics) >= 3
        assert len(q.evaluation_criteria) >= 3


def test_split_sentences_handles_bullets_and_headings() -> None:
    text = "## Heading\n- First bullet point here [1].\n- Second one. Third sentence [2]."
    assert split_sentences(text) == ["First bullet point here [1].", "Second one.", "Third sentence [2]."]


def test_citation_validity_is_a_precision(snapshot_factory) -> None:
    snap = snapshot_factory()
    value, count = citation_validity(snap)
    assert value == 1.0 and count >= 3

    bad = snap.report.model_copy(update={"sections": [
        ReportSection(heading="Findings", content="Supported statement about pilot lines [1]. Fabricated reference [9].")
    ], "executive_summary": "Summary without citations."})
    value, count = citation_validity(snap.model_copy(update={"report": bad}))
    assert count == 2 and value == 0.5


def test_citation_to_tampered_bibliography_url_is_invalid(snapshot_factory) -> None:
    snap = snapshot_factory()
    bib = list(snap.report.bibliography)
    bib[0] = bib[0].model_copy(update={"url": "https://fabricated.example.com/x"})
    snap = snap.model_copy(update={"report": snap.report.model_copy(update={"bibliography": bib})})
    value, _ = citation_validity(snap)
    assert value is not None and value < 1.0


def test_topic_coverage_is_a_recall_over_expected_subtopics(snapshot_factory) -> None:
    snap = snapshot_factory()
    report = snap.report.model_copy(update={"sections": [
        ReportSection(heading="Production", content="Pilot production lines target 2027 according to the timeline [1]."),
        ReportSection(heading="Safety", content="Dendrite suppression in sulfide electrolytes improved [3]."),
    ]})
    coverage, covered, missing = topic_coverage(snap.model_copy(update={"report": report}), QUESTION)
    assert coverage == pytest.approx(2 / 3)
    assert missing == ["recycling economics"]
    assert len(covered) == 2


def test_claim_support_and_unsupported_rate(snapshot_factory) -> None:
    snap = snapshot_factory()
    report = snap.report.model_copy(update={
        "executive_summary": "Short summary.",
        "sections": [
            ReportSection(heading="Findings", content=(
                "Pilot lines target 2027 for limited production of solid-state cells [1]. "
                "Quantum entanglement enables faster interplanetary communication networks today [2]. "
                "Experts broadly agree that this technology will dominate every market soon."
            )),
            ReportSection(heading="Limitations and Research Gaps", content="Only abstracts were reviewed for academic sources here."),
        ],
    })
    support, unsupported_rate, n_claims = claim_support(snap.model_copy(update={"report": report}))
    assert n_claims == 3  # limitations section and short sentences are not claims
    assert support == pytest.approx(1 / 2)  # 2 cited claims, only the first overlaps its source
    assert unsupported_rate == pytest.approx(2 / 3)  # off-topic citation + uncited claim


def test_source_diversity_normalized_entropy(snapshot_factory) -> None:
    snap = snapshot_factory()
    value, domains = source_diversity(snap)
    assert value == pytest.approx(1.0) and domains == 3  # three sources, three different domains

    same = [SourceRecord(source_id=f"WEB-00{i}", title="t", url=f"https://same.example.org/{i}") for i in range(1, 5)]
    value, domains = source_diversity(snap.model_copy(update={"web_sources": same, "academic_sources": []}))
    assert value == 0.0 and domains == 1
    value, _ = source_diversity(snap.model_copy(update={"web_sources": [], "academic_sources": []}))
    assert value is None


def test_evaluate_snapshot_records_provenance(snapshot_factory) -> None:
    metrics = evaluate_snapshot(snapshot_factory(), QUESTION)
    assert metrics.metric_provenance["citation_validity"] == MetricProvenance.DETERMINISTIC
    assert metrics.metric_provenance["topic_coverage"] == MetricProvenance.AUTOMATIC_LEXICAL
    assert metrics.api_calls == 10 and metrics.total_tokens == 1500
    assert metrics.source_count == 3


def test_sign_test_p_values() -> None:
    assert sign_test_p_value(0, 0) == 1.0
    assert sign_test_p_value(5, 0) == pytest.approx(2 / 32)
    assert sign_test_p_value(10, 0) == pytest.approx(2 / 1024)
    assert sign_test_p_value(6, 6) == 1.0
    assert sign_test_p_value(9, 1) == pytest.approx(2 * (1 + 10) / 1024)


def _record(qid: str, arch: ArchitectureType, **metrics) -> BenchmarkComparisonRecord:
    return BenchmarkComparisonRecord(
        benchmark_run_id="RUN", question_id=qid, domain="d", architecture=arch, provider="mock",
        model_name="m", research_id=f"{qid}-{arch.value}", status="completed",
        metrics=EvaluationMetrics(**metrics),
    )


def test_compare_respects_metric_direction_and_reports_humans() -> None:
    A, B = ArchitectureType.SINGLE_AGENT, ArchitectureType.MULTI_AGENT
    records = [
        _record("Q1", A, topic_coverage=0.4, unsupported_claim_rate=0.5, execution_time_seconds=10, api_calls=5),
        _record("Q1", B, topic_coverage=0.8, unsupported_claim_rate=0.2, execution_time_seconds=30, api_calls=9),
        _record("Q2", A, topic_coverage=0.6, unsupported_claim_rate=0.3, execution_time_seconds=12, api_calls=5),
        _record("Q2", B, topic_coverage=0.6, unsupported_claim_rate=0.4, execution_time_seconds=25, api_calls=9),
    ]
    records[1].human_review = HumanReviewScore(factual_grounding_score=5)
    summary = compare(records)
    paired = {p.metric: p for p in summary.paired}

    assert (paired["topic_coverage"].multi_better, paired["topic_coverage"].ties) == (1, 1)
    # lower is better: B improves Q1 but is worse on Q2
    assert (paired["unsupported_claim_rate"].multi_better, paired["unsupported_claim_rate"].multi_worse) == (1, 1)
    assert paired["execution_time_seconds"].multi_worse == 2
    assert paired["citation_validity"].n_pairs == 0  # undefined values are skipped, not zero
    human = [s for s in summary.human_scores if s.n and s.score == "factual_grounding_score"]
    assert human[0].architecture == B and human[0].mean == 5.0
    assert not math.isnan(paired["api_calls"].mean_difference)
    assert "Paired comparison" in to_markdown(summary, records)

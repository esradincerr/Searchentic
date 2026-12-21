"""Unit tests for research history (ReportService) and analytics (MetricsService)."""

from __future__ import annotations

import pytest

from database.database import get_session
from database.repositories import ResearchRepository
from models.report import ReportSection
from models.research import ApiUsageStats
from services.metrics_service import MetricsService
from services.report_service import ReportService

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("isolated_db")]


def _save(snapshot) -> None:
    with get_session() as db:
        ResearchRepository(db).save_snapshot(snapshot)


# ------------------------------------------------------- citation validation


def test_stored_report_citations_validate(snapshot_factory) -> None:
    result = ReportService.validate_citations(snapshot_factory())
    assert result is not None
    assert result.is_valid is True
    assert result.cited_numbers == [1, 2, 3]


def test_validation_detects_tampered_bibliography_url(snapshot_factory) -> None:
    snap = snapshot_factory()
    bib = [e.model_copy() for e in snap.report.bibliography]
    bib[0] = bib[0].model_copy(update={"url": "https://fabricated.example.com/paper"})
    snap = snap.model_copy(update={"report": snap.report.model_copy(update={"bibliography": bib})})

    result = ReportService.validate_citations(snap)
    assert result is not None and result.is_valid is False
    assert any("do not match stored source metadata" in w for w in result.warnings)


def test_validation_detects_citation_without_bibliography_entry(snapshot_factory) -> None:
    snap = snapshot_factory()
    report = snap.report.model_copy(
        update={
            "markdown_content": "",
            "sections": [ReportSection(heading="Findings", content="Unsupported number [9].")],
        }
    )
    result = ReportService.validate_citations(snap.model_copy(update={"report": report}))
    assert result is not None and result.is_valid is False
    assert 9 in result.invalid_citation_numbers


def test_validation_returns_none_without_report(snapshot_factory) -> None:
    assert ReportService.validate_citations(snapshot_factory(with_report=False)) is None


# ------------------------------------------------------------------ history


def test_history_open_search_and_delete_with_exports(snapshot_factory, tmp_path) -> None:
    service = ReportService(reports_dir=tmp_path)
    _save(snapshot_factory("R-1"))
    _save(snapshot_factory("R-2", query="Quantum error correction progress"))
    export_file = tmp_path / "report_R-1.md"
    export_file.write_text("# exported", encoding="utf-8")

    assert service.count_sessions() == 2
    assert [s.research_id for s in service.list_history(search="quantum")] == ["R-2"]
    opened = service.get_snapshot("R-1")
    assert opened is not None and opened.report is not None
    assert len(opened.web_sources) == 2

    assert service.delete_session("R-1") is True
    assert not export_file.exists()
    assert service.get_snapshot("R-1") is None
    assert service.delete_session("R-1") is False
    assert service.count_sessions() == 1


# ------------------------------------------------------------------ metrics


def test_analytics_on_empty_database_reports_no_data() -> None:
    summary = MetricsService().get_analytics()
    assert summary.total_sessions == 0
    assert summary.avg_duration_sec is None
    assert summary.total_tokens is None
    assert summary.total_estimated_cost_usd is None
    assert summary.avg_final_quality_score is None


def test_analytics_aggregates_only_real_values(snapshot_factory) -> None:
    _save(snapshot_factory("R-1"))  # 1500 tokens, no cost, final quality 78
    no_tokens = ApiUsageStats(llm_calls=3)  # e.g. a provider that reports no token usage
    _save(snapshot_factory("R-2", api_usage=no_tokens, retry_count=0, total_duration_sec=2.4))
    priced = ApiUsageStats(llm_calls=2, prompt_tokens=100, completion_tokens=50, total_tokens=150, estimated_cost_usd=0.002)
    _save(snapshot_factory("R-3", api_usage=priced, iterations=[], retry_count=2))

    summary = MetricsService().get_analytics()
    assert summary.total_sessions == 3
    assert summary.completed_sessions == 3
    assert summary.total_web_sources == 6
    assert summary.total_academic_sources == 3
    # Sessions without token data are excluded instead of being counted as zero
    assert summary.sessions_with_token_data == 2
    assert summary.total_tokens == 1650
    assert summary.avg_tokens_per_session == 825.0
    assert summary.sessions_with_cost_data == 1
    assert summary.total_estimated_cost_usd == pytest.approx(0.002)
    # Average of each session's final Critic iteration (78, 78), R-3 has no iterations
    assert summary.avg_final_quality_score == 78.0
    assert summary.refinement_distribution == {0: 1, 1: 1, 2: 1}
    assert summary.total_refinements == 3
    assert summary.avg_duration_sec == pytest.approx((5.6 + 2.4 + 5.6) / 3, abs=1e-3)
    critic = next(a for a in summary.agent_durations if a.agent_name == "critic_agent")
    assert critic.executions == 6
    assert critic.avg_duration_sec == pytest.approx(0.35)


def test_session_timeline_is_chronological(snapshot_factory) -> None:
    _save(snapshot_factory("R-1"))
    timeline = MetricsService().get_session_timeline("R-1")
    assert len(timeline) == 7
    assert timeline[0]["agent"] == "planner_agent"
    assert timeline[-1]["agent"] == "writer_agent"

"""Unit tests for the SQLite schema, transactions, cascades, and repositories."""

from __future__ import annotations

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError

from database.database import get_engine, get_session, health_check
from database.models import (
    AcademicPublication,
    AgentExecution,
    EvaluationResult,
    Evidence,
    ResearchIteration,
    ResearchReport,
    ResearchSession,
    Source,
)
from database.repositories import EvaluationRepository, ResearchRepository
from models.evidence import EvidenceRecord
from models.session import SessionStatus
from models.source import SourceRecord

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("isolated_db")]

CHILD_TABLES = (Source, AcademicPublication, Evidence, ResearchReport, AgentExecution, ResearchIteration, EvaluationResult)


def _count(model) -> int:
    with get_session() as db:
        return int(db.execute(select(func.count()).select_from(model)).scalar_one())


def _save(snapshot) -> list[str]:
    with get_session() as db:
        return ResearchRepository(db).save_snapshot(snapshot)


def test_health_check_and_foreign_keys_enabled() -> None:
    assert health_check() is True
    with get_engine().connect() as conn:
        assert conn.execute(text("PRAGMA foreign_keys")).scalar_one() == 1


def test_snapshot_round_trip_preserves_every_field(snapshot_factory) -> None:
    original = snapshot_factory()
    assert _save(original) == []

    with get_session() as db:
        loaded = ResearchRepository(db).get_snapshot(original.research_id)

    assert loaded is not None
    assert loaded.model_dump(mode="json") == original.model_dump(mode="json")
    # DOI normalization survives persistence
    assert loaded.academic_sources[0].doi == "10.48550/arxiv.2401.00001"
    assert loaded.final_critic_feedback is not None
    assert loaded.final_critic_feedback.overall_quality_score == 78


def test_loaded_datetimes_are_timezone_aware(snapshot_factory) -> None:
    snap = snapshot_factory()
    _save(snap)
    with get_session() as db:
        loaded = ResearchRepository(db).get_snapshot(snap.research_id)
    assert loaded is not None
    assert loaded.created_at.tzinfo is not None
    assert loaded.web_sources[0].retrieved_at.tzinfo is not None
    assert loaded.agent_executions[0].started_at.tzinfo is not None


def test_save_is_idempotent_and_replaces_child_records(snapshot_factory) -> None:
    snap = snapshot_factory()
    _save(snap)
    _save(snap)
    assert _count(ResearchSession) == 1
    assert _count(Source) == 2
    assert _count(Evidence) == 2

    # Refinement can drop or replace records: the stored aggregate must follow the snapshot
    trimmed = snap.model_copy(
        update={
            "web_sources": snap.web_sources[:1],
            "evidence": [snap.evidence[0]],
            "status": SessionStatus.FAILED,
        }
    )
    _save(trimmed)
    assert _count(Source) == 1
    assert _count(Evidence) == 1
    with get_session() as db:
        loaded = ResearchRepository(db).get_snapshot(snap.research_id)
    assert loaded is not None and loaded.status == SessionStatus.FAILED


def test_delete_cascades_to_every_child_table(snapshot_factory) -> None:
    snap = snapshot_factory()
    _save(snap)
    with get_session() as db:
        EvaluationRepository(db).add(
            snap.research_id,
            benchmark_run_id="RUN-1",
            benchmark_question_id="Q01",
            architecture_type="multi_agent",
            model_name="mock",
            metrics={"citation_validity": 1.0},
            metric_provenance={"citation_validity": "deterministic"},
        )
    for model in CHILD_TABLES:
        assert _count(model) > 0, model.__tablename__

    with get_session() as db:
        assert ResearchRepository(db).delete(snap.research_id) is True
        assert ResearchRepository(db).delete("does-not-exist") is False

    assert _count(ResearchSession) == 0
    for model in CHILD_TABLES:
        assert _count(model) == 0, f"orphaned rows left in {model.__tablename__}"


def test_database_level_cascade_without_orm(snapshot_factory) -> None:
    """ON DELETE CASCADE must work even for raw SQL deletes (FK pragma enabled)."""
    _save(snapshot_factory())
    with get_engine().begin() as conn:
        conn.execute(text("DELETE FROM research_sessions"))
    for model in CHILD_TABLES:
        assert _count(model) == 0


def test_failed_save_rolls_back_the_whole_transaction(snapshot_factory) -> None:
    snap = snapshot_factory()
    duplicate = snap.web_sources[0].model_copy(update={"url": "https://other.example.org/x"})
    broken = snap.model_copy(update={"web_sources": [*snap.web_sources, duplicate]})

    with pytest.raises(IntegrityError):
        _save(broken)

    assert _count(ResearchSession) == 0
    assert _count(Source) == 0


def test_orphan_evidence_is_skipped_and_reported(snapshot_factory) -> None:
    snap = snapshot_factory()
    orphan = EvidenceRecord(
        evidence_id="EV-WEB-999-01", source_id="WEB-999", subtopic="x", excerpt="unregistered"
    )
    warnings = _save(snap.model_copy(update={"evidence": [*snap.evidence, orphan]}))

    assert len(warnings) == 1 and "EV-WEB-999-01" in warnings[0]
    assert _count(Evidence) == 2
    with get_session() as db:
        loaded = ResearchRepository(db).get_snapshot(snap.research_id)
    assert loaded is not None
    assert warnings[0] in loaded.error_logs


def test_list_summaries_search_status_and_like_escaping(snapshot_factory) -> None:
    _save(snapshot_factory("R-1"))
    _save(snapshot_factory("R-2", query="Large language models in healthcare", with_report=False,
                           status=SessionStatus.FAILED, web_sources=[], academic_sources=[], evidence=[]))
    _save(snapshot_factory("R-3", query="100% renewable grids", with_report=False))

    with get_session() as db:
        repo = ResearchRepository(db)
        assert {s.research_id for s in repo.list_summaries()} == {"R-1", "R-2", "R-3"}
        assert [s.research_id for s in repo.list_summaries(search="healthcare")] == ["R-2"]
        # search also matches report titles
        assert [s.research_id for s in repo.list_summaries(search="Current Status")] == ["R-1"]
        # '%' is matched literally, not as a wildcard
        assert [s.research_id for s in repo.list_summaries(search="100%")] == ["R-3"]
        assert [s.research_id for s in repo.list_summaries(status=SessionStatus.FAILED)] == ["R-2"]
        summary = next(s for s in repo.list_summaries() if s.research_id == "R-1")
        assert summary.web_source_count == 2
        assert summary.academic_source_count == 1
        assert summary.overall_quality_score == 78  # final iteration, not the first
        assert summary.citations_valid is True
        assert repo.count() == 3


def test_check_constraint_rejects_invalid_depth() -> None:
    with pytest.raises(IntegrityError):
        with get_session() as db:
            db.add(ResearchSession(research_id="bad", query="q", depth="extreme"))


def test_source_url_must_be_http() -> None:
    with pytest.raises(ValueError):
        SourceRecord(source_id="WEB-001", title="x", url="ftp://example.org/file")


def test_evaluation_repository_add_list_review_and_validation(snapshot_factory) -> None:
    snap = snapshot_factory()
    _save(snap)
    with get_session() as db:
        repo = EvaluationRepository(db)
        eval_id = repo.add(
            snap.research_id,
            benchmark_run_id="RUN-1",
            benchmark_question_id="Q01",
            architecture_type="multi_agent",
            model_name="mock",
            metrics={"citation_validity": 0.9, "api_calls": 10},
            metric_provenance={"citation_validity": "deterministic"},
        )
        with pytest.raises(ValueError):
            repo.add(snap.research_id, benchmark_run_id="RUN-1", benchmark_question_id="Q01",
                     architecture_type="multi_agent", model_name="m", metrics={"made_up": 1.0},
                     metric_provenance={})
        with pytest.raises(ValueError):
            repo.add("unknown", benchmark_run_id="RUN-1", benchmark_question_id="Q01",
                     architecture_type="multi_agent", model_name="m", metrics={}, metric_provenance={})
        assert repo.set_human_review(eval_id, {"reviewer": "TA", "clarity_score": 4}) is True

    with get_session() as db:
        results = EvaluationRepository(db).list_results("RUN-1")
    assert len(results) == 1
    assert results[0]["citation_validity"] == 0.9
    assert results[0]["human_review"]["clarity_score"] == 4

"""ReportService: research history access and stored-report citation validation.

All methods return Pydantic snapshots/summaries so callers (UI, CLI, exporters)
never hold ORM rows bound to a closed database session.
"""

from __future__ import annotations

import logging
from pathlib import Path

from config import get_settings
from database.database import get_session, init_db
from database.repositories import ResearchRepository
from models.report import CitationValidationResult
from models.session import ResearchSessionSummary, ResearchSnapshot, SessionStatus
from models.source import normalize_url
from tools.citation_validator import CitationValidator
from tools.source_registry import SourceRegistry

logger = logging.getLogger("researchai.services.report")

EXPORT_EXTENSIONS = ("md", "json", "pdf")


class ReportService:
    """Read, search, validate and delete stored research sessions."""

    def __init__(self, reports_dir: Path | None = None) -> None:
        self.reports_dir = Path(reports_dir or get_settings().reports_dir)
        init_db()

    # ------------------------------------------------------------- history

    def list_history(
        self,
        *,
        search: str | None = None,
        status: SessionStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ResearchSessionSummary]:
        with get_session() as db:
            return ResearchRepository(db).list_summaries(
                search=search, status=status, limit=limit, offset=offset
            )

    def count_sessions(self) -> int:
        with get_session() as db:
            return ResearchRepository(db).count()

    def get_snapshot(self, research_id: str) -> ResearchSnapshot | None:
        with get_session() as db:
            return ResearchRepository(db).get_snapshot(research_id)

    def delete_session(self, research_id: str, *, remove_exports: bool = True) -> bool:
        """Delete a session and all child records; optionally remove its exported files."""
        with get_session() as db:
            deleted = ResearchRepository(db).delete(research_id)
        if deleted and remove_exports:
            for ext in EXPORT_EXTENSIONS:
                path = self.reports_dir / f"report_{research_id}.{ext}"
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("Could not remove exported file %s: %s", path, exc)
        return deleted

    # ---------------------------------------------------------- validation

    @staticmethod
    def validate_citations(snapshot: ResearchSnapshot) -> CitationValidationResult | None:
        """Re-run deterministic citation validation against the snapshot's stored sources.

        In addition to the Writer-time checks (invalid [n] numbers, unregistered
        source IDs, unreferenced entries), this verifies that every bibliography
        entry's URL and title still match the stored source record, so a tampered
        or corrupted reference cannot pass as valid.
        """
        report = snapshot.report
        if report is None:
            return None
        registry = SourceRegistry.from_records(
            web_sources=snapshot.web_sources,
            academic_sources=snapshot.academic_sources,
            evidence=snapshot.evidence,
        )
        result = CitationValidator().validate_report(
            report=report,
            registry=registry,
            evidence_records=snapshot.evidence,
            claims=snapshot.analysis.claims if snapshot.analysis else (),
        )

        stored: dict[str, tuple[str, str]] = {
            s.source_id: (s.title, s.url) for s in snapshot.web_sources
        }
        stored.update({p.source_id: (p.paper_title, p.paper_url) for p in snapshot.academic_sources})
        mismatched: list[str] = []
        for entry in report.bibliography:
            record = stored.get(entry.source_id)
            if record is None:
                continue  # already reported as a missing source ID
            title, url = record
            if normalize_url(entry.url) != normalize_url(url) or entry.title.strip() != title.strip():
                mismatched.append(entry.source_id)

        numbers = [e.citation_number for e in report.bibliography]
        duplicate_numbers = sorted({n for n in numbers if numbers.count(n) > 1})

        warnings = list(result.warnings)
        if mismatched:
            warnings.append(f"Bibliography entries do not match stored source metadata: {mismatched}.")
        if duplicate_numbers:
            warnings.append(f"Duplicate bibliography citation numbers: {duplicate_numbers}.")
        return result.model_copy(
            update={
                "is_valid": result.is_valid and not mismatched and not duplicate_numbers,
                "warnings": warnings,
            }
        )

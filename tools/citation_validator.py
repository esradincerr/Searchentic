"""Deterministic structural citation and evidence validation."""

from __future__ import annotations

import re
from typing import Iterable

from models.evidence import ClaimRecord, EvidenceRecord
from models.report import BibliographyEntry, CitationValidationResult, ResearchReport
from tools.source_registry import SourceRegistry

# Matches [1] or [1, 2] inline citations while ignoring markdown links [label](url)
_INLINE_CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\](?!\()")


def extract_inline_citation_numbers(text: str) -> list[int]:
    """Extract ordered unique citation integers referenced as [n] or [1, 2] in text."""
    seen: set[int] = set()
    ordered: list[int] = []
    for match in _INLINE_CITATION_PATTERN.finditer(text):
        raw_group = match.group(1)
        for token in raw_group.split(","):
            num = int(token.strip())
            if num not in seen:
                seen.add(num)
                ordered.append(num)
    return ordered


def _strip_references_section(markdown: str) -> str:
    """Exclude the trailing References / Kaynakça section when scanning inline body citations."""
    lines = markdown.splitlines()
    body_lines: list[str] = []
    for line in lines:
        stripped = line.strip().lower()
        if stripped in {"## references", "## kaynakça", "# references", "# kaynakça"}:
            break
        body_lines.append(line)
    return "\n".join(body_lines)


class CitationValidator:
    """Verifies structural integrity of citations, bibliography entries, and evidence links."""

    def validate_report(
        self,
        report: ResearchReport,
        registry: SourceRegistry,
        evidence_records: Iterable[EvidenceRecord] = (),
        claims: Iterable[ClaimRecord] = (),
    ) -> CitationValidationResult:
        """Validate inline citations, bibliography entries, and evidence/claim source IDs."""
        if report.markdown_content:
            text_to_scan = _strip_references_section(report.markdown_content)
        else:
            text_to_scan = "\n".join(
                [report.executive_summary]
                + [
                    section.content
                    for section in report.sections
                    if section.heading.strip().lower() not in {"references", "kaynakça"}
                ]
            )
        cited_numbers = extract_inline_citation_numbers(text_to_scan)

        bib_by_number: dict[int, BibliographyEntry] = {
            entry.citation_number: entry for entry in report.bibliography
        }
        valid_source_ids = registry.all_source_ids()

        invalid_numbers = [num for num in cited_numbers if num not in bib_by_number]
        unreferenced_bib_numbers = [
            num for num in sorted(bib_by_number.keys()) if num not in cited_numbers
        ]

        missing_source_ids: list[str] = []
        for entry in report.bibliography:
            if entry.source_id not in valid_source_ids:
                missing_source_ids.append(entry.source_id)

        for section in report.sections:
            for sid in section.cited_source_ids:
                if sid not in valid_source_ids and sid not in missing_source_ids:
                    missing_source_ids.append(sid)

        warnings: list[str] = []
        if not cited_numbers and report.bibliography:
            warnings.append("Report contains a bibliography but no inline [n] citations were detected.")
        if unreferenced_bib_numbers:
            warnings.append(
                f"Unreferenced bibliography entries present: {unreferenced_bib_numbers}."
            )

        for ev in evidence_records:
            if ev.source_id not in valid_source_ids and ev.source_id not in missing_source_ids:
                missing_source_ids.append(ev.source_id)

        for claim in claims:
            for sid in claim.supporting_source_ids:
                if sid not in valid_source_ids and sid not in missing_source_ids:
                    missing_source_ids.append(sid)

        if invalid_numbers:
            warnings.append(f"Invalid inline citation numbers with no bibliography entry: {invalid_numbers}.")
        if missing_source_ids:
            warnings.append(f"References to unregistered source IDs: {missing_source_ids}.")

        is_valid = len(invalid_numbers) == 0 and len(missing_source_ids) == 0
        return CitationValidationResult(
            is_valid=is_valid,
            cited_numbers=cited_numbers,
            invalid_citation_numbers=invalid_numbers,
            unreferenced_bibliography_numbers=unreferenced_bib_numbers,
            missing_source_ids=missing_source_ids,
            warnings=warnings,
        )

"""Unit tests for Markdown, JSON, and PDF exports."""

from __future__ import annotations

import io
import json

import pytest
from pypdf import PdfReader

from config import Settings
from models.report import ReportSection
from models.research import OutputLanguage
from services.export_service import (
    ExportError,
    ExportFormat,
    ExportService,
    _inline,
    export_json,
    export_markdown,
    export_pdf,
)

pytestmark = pytest.mark.unit

FAKE_SECRET = "tvly-THIS-IS-A-FAKE-TEST-KEY-123"


@pytest.fixture
def plain_settings(monkeypatch: pytest.MonkeyPatch, tmp_path) -> Settings:
    for var in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    return Settings(_env_file=None, reports_dir=tmp_path / "reports")


def _pdf_text(data: bytes) -> tuple[int, str]:
    reader = PdfReader(io.BytesIO(data))
    return len(reader.pages), "\n".join(page.extract_text() or "" for page in reader.pages)


# ---------------------------------------------------------------- Markdown


def test_markdown_contains_report_metadata_citations_and_quality_appendix(snapshot_factory, plain_settings) -> None:
    snap = snapshot_factory()
    md = export_markdown(snap, plain_settings)

    assert md.startswith("# Solid-State Batteries: Current Status\n")
    assert md.count("# Solid-State Batteries: Current Status") == 1
    assert snap.query in md
    assert snap.research_id in md
    assert "[1]" in md and "## References" in md
    assert "https://arxiv.org/abs/2401.00001" in md
    assert "Appendix: Research Quality Notes" in md
    assert "heuristic" in md.lower()
    assert "78/100" in md  # final iteration score, not the first
    assert "DEMONSTRATION MODE" not in md


def test_markdown_demo_banner_and_turkish_labels(snapshot_factory, plain_settings) -> None:
    snap = snapshot_factory(language=OutputLanguage.TURKISH, is_demo=True)
    md = export_markdown(snap, plain_settings)

    assert "GÖSTERİM MODU" in md
    assert "Araştırma sorusu" in md
    assert "İşlemci ğüşçöİĞÜŞÇÖ" in md
    assert "## Kaynakça" in md


def test_export_without_report_raises(snapshot_factory, plain_settings) -> None:
    snap = snapshot_factory(with_report=False)
    for exporter in (export_markdown, export_json, export_pdf):
        with pytest.raises(ExportError):
            exporter(snap, plain_settings)


# -------------------------------------------------------------------- JSON


def test_json_export_structure_sources_metrics_and_quality(snapshot_factory, plain_settings) -> None:
    payload = json.loads(export_json(snapshot_factory(), plain_settings))

    assert payload["meta"]["schema_version"] == "1.0"
    assert payload["meta"]["research_id"] == "RES-TEST-001"
    assert payload["session"]["query"].startswith("What limits")
    assert payload["report"]["bibliography"][0]["citation_number"] == 1
    web = payload["sources"]["web"]
    assert {s["source_id"] for s in web} == {"WEB-001", "WEB-002"}
    assert web[0]["domain"] == "example.org"
    assert web[1]["author"] is None  # unknown metadata stays explicitly unknown
    paper = payload["sources"]["academic"][0]
    assert paper["access_level"] == "abstract"
    assert paper["is_preprint"] is True
    assert paper["doi"] == "10.48550/arxiv.2401.00001"
    assert len(payload["evidence"]) == 2
    assert [it["iteration"] for it in payload["quality"]["iterations"]] == [1, 2]
    assert payload["quality"]["citation_validation"]["is_valid"] is True
    assert len(payload["agent_executions"]) == 7
    assert payload["api_usage"]["total_tokens"] == 1500


def test_json_export_has_no_credential_fields(snapshot_factory, plain_settings) -> None:
    content = export_json(snapshot_factory(), plain_settings).lower()
    for forbidden in ("api_key", "password", "secret"):
        assert forbidden not in content


def test_configured_secret_values_are_redacted_from_every_format(snapshot_factory, monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    settings = Settings(_env_file=None, tavily_api_key=FAKE_SECRET, reports_dir=tmp_path)
    snap = snapshot_factory()
    # Simulate a key leaking into retrieved content (e.g. an echoed error message)
    leaked = snap.web_sources[0].model_copy(update={"relevant_evidence": f"token={FAKE_SECRET}"})
    report = snap.report.model_copy(
        update={"executive_summary": f"Summary mentioning {FAKE_SECRET} [1]."}
    )
    snap = snap.model_copy(update={"web_sources": [leaked, snap.web_sources[1]], "report": report})

    assert FAKE_SECRET not in export_markdown(snap, settings)
    assert FAKE_SECRET not in export_json(snap, settings)
    _, text = _pdf_text(export_pdf(snap, settings))
    assert FAKE_SECRET not in text
    assert "[REDACTED]" in text


# --------------------------------------------------------------------- PDF


def test_pdf_has_required_sections_citations_and_page_numbers(snapshot_factory, plain_settings) -> None:
    data = export_pdf(snapshot_factory(), plain_settings)
    assert data[:5] == b"%PDF-"

    pages, text = _pdf_text(data)
    assert "Solid-State Batteries: Current Status" in text
    assert "Generated" in text and "2026-11-25" in text
    assert "Executive Summary" in text
    for heading in ("Introduction", "Key Findings", "Detailed Analysis", "Limitations and Research Gaps", "References"):
        assert heading in text
    assert "[1]" in text and "[3]" in text
    assert "arxiv.org/abs/2401.00001" in text
    assert f"Page 1 of {pages}" in text
    assert f"Page {pages} of {pages}" in text


def test_pdf_renders_turkish_characters(snapshot_factory, plain_settings) -> None:
    snap = snapshot_factory(language=OutputLanguage.TURKISH)
    _, text = _pdf_text(export_pdf(snap, plain_settings))

    assert "Katı Hal Bataryaları: Güncel Durum" in text
    assert "İşlemci ğüşçöİĞÜŞÇÖ" in text
    assert "Yönetici Özeti" in text
    assert "Kaynakça" in text
    assert "Sayfa 1 /" in text


def test_pdf_paginates_long_reports(snapshot_factory, plain_settings) -> None:
    snap = snapshot_factory()
    long_sections = [
        ReportSection(heading=f"Section {i}", content=("Long evidence-based paragraph [1]. " * 40))
        for i in range(25)
    ]
    snap = snap.model_copy(update={"report": snap.report.model_copy(update={"sections": long_sections})})
    pages, text = _pdf_text(export_pdf(snap, plain_settings))

    assert pages > 3
    assert f"Page {pages} of {pages}" in text


def test_pdf_escapes_markup_in_untrusted_text(snapshot_factory, plain_settings) -> None:
    snap = snapshot_factory()
    hostile = ReportSection(heading="Edge <cases> & more", content='Text with <script>alert("x")</script> & <b>tags [1]')
    snap = snap.model_copy(update={"report": snap.report.model_copy(update={"sections": [hostile]})})
    _, text = _pdf_text(export_pdf(snap, plain_settings))
    assert "<script>" in text  # rendered literally, not interpreted as markup


def test_inline_markdown_conversion_escapes_before_formatting() -> None:
    assert _inline("**bold** & <x>") == "<b>bold</b> &amp; &lt;x&gt;"
    assert _inline("see [docs](https://example.org/a?b=1&c=2)").startswith('see <a href="https://example.org/a?b=1&amp;c=2"')
    assert _inline("citation [1] stays") == "citation [1] stays"


# ------------------------------------------------------------------ facade


def test_export_service_render_and_save(snapshot_factory, plain_settings, tmp_path) -> None:
    service = ExportService(output_dir=tmp_path / "out", settings=plain_settings)
    snap = snapshot_factory()

    for fmt in ExportFormat:
        path = service.save(snap, fmt)
        assert path.name == f"report_{snap.research_id}.{fmt.value}"
        assert path.stat().st_size > 0
    # Markdown is deterministic; PDF/JSON embed creation timestamps
    assert (tmp_path / "out" / f"report_{snap.research_id}.md").read_bytes() == service.render(snap, "md")
    assert (tmp_path / "out" / f"report_{snap.research_id}.pdf").read_bytes()[:5] == b"%PDF-"
    assert ExportFormat.PDF.mime_type == "application/pdf"
    assert service.render(snap, "md").decode("utf-8").startswith("# ")

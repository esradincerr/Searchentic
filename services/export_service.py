"""Export research reports as Markdown, JSON, and PDF.

All exporters take a ``ResearchSnapshot`` (never ORM rows) and return the rendered
document (``str`` / ``bytes``) so the UI can offer downloads without touching disk;
``ExportService.save`` writes a file to the reports directory when needed.

PDF rendering uses ReportLab with the Bitstream Vera family bundled inside the
ReportLab package (Bitstream Vera license: free redistribution and embedding).
Vera covers Latin-1 plus Latin Extended-A, which includes every Turkish letter
(ç ğ ı İ ö ş ü and capitals). Scripts outside that range (e.g. CJK titles of
retrieved sources) are not covered.

As defence in depth, every export is scrubbed of the configured API key values.
"""

from __future__ import annotations

import io
import json
import logging
import re
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as _xml_escape

import reportlab
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import Settings, get_settings
from models.report import BibliographyEntry, ResearchReport
from models.session import ResearchSnapshot
from tools.localization import localize_snapshot, t

logger = logging.getLogger("researchai.services.export")

EXPORT_SCHEMA_VERSION = "1.0"


class ExportFormat(str, Enum):
    MARKDOWN = "md"
    JSON = "json"
    PDF = "pdf"

    @property
    def mime_type(self) -> str:
        return {
            ExportFormat.MARKDOWN: "text/markdown",
            ExportFormat.JSON: "application/json",
            ExportFormat.PDF: "application/pdf",
        }[self]


class ExportError(RuntimeError):
    """Raised when a snapshot cannot be exported (e.g. it has no report)."""


# ---------------------------------------------------------------------------
# Localized labels
# ---------------------------------------------------------------------------

LABELS: dict[str, dict[str, str]] = {
    "en": {
        "executive_summary": "Executive Summary",
        "key_findings": "Key Findings",
        "limitations": "Limitations and Research Gaps",
        "references": "References",
        "no_references": "No verified sources were retrieved for this session.",
        "page": "Page {page} of {total}",
        "generated": "Generated",
        "query": "Research question",
        "research_id": "Research ID",
        "depth": "Research depth",
        "language": "Language",
        "language_name": "English",
        "model": "LLM",
        "status": "Status",
        "sources": "Sources",
        "sources_value": "{web} web, {academic} academic",
        "iterations": "Refinement iterations",
        "quality": "Appendix: Research Quality Notes",
        "quality_note": (
            "Scores are heuristic assessments produced by the Critic Agent. They are not "
            "independently verified measures of factual accuracy."
        ),
        "overall": "Overall quality (heuristic)",
        "coverage": "Topic coverage",
        "support": "Evidence support",
        "diversity": "Source diversity",
        "citations": "Citation validation (deterministic)",
        "citations_valid": "Structurally valid",
        "citations_invalid": "Issues detected",
        "unresolved": "Unresolved issues",
        "demo": (
            "DEMONSTRATION MODE: this report was produced with mock providers. "
            "Its sources and findings are synthetic and must not be cited as research."
        ),
        "access_abstract": "abstract only",
        "access_full_text": "full text",
        "preprint": "preprint",
    },
    "tr": {
        "executive_summary": "Yönetici Özeti",
        "key_findings": "Temel Bulgular",
        "limitations": "Sınırlamalar ve Araştırma Boşlukları",
        "references": "Kaynakça",
        "no_references": "Bu oturum için doğrulanmış kaynak bulunamadı.",
        "page": "Sayfa {page} / {total}",
        "generated": "Oluşturulma",
        "query": "Araştırma sorusu",
        "research_id": "Araştırma No",
        "depth": "Araştırma derinliği",
        "language": "Dil",
        "language_name": "Türkçe",
        "model": "LLM",
        "status": "Durum",
        "sources": "Kaynaklar",
        "sources_value": "{web} web, {academic} akademik",
        "iterations": "İyileştirme yinelemeleri",
        "quality": "Ek: Araştırma Kalitesi Notları",
        "quality_note": (
            "Puanlar Eleştirmen Ajan tarafından üretilen sezgisel değerlendirmelerdir; "
            "bağımsız olarak doğrulanmış olgusal doğruluk ölçüleri değildir."
        ),
        "overall": "Genel kalite (sezgisel)",
        "coverage": "Konu kapsamı",
        "support": "Kanıt desteği",
        "diversity": "Kaynak çeşitliliği",
        "citations": "Atıf doğrulaması (deterministik)",
        "citations_valid": "Yapısal olarak geçerli",
        "citations_invalid": "Sorun tespit edildi",
        "unresolved": "Çözülemeyen sorunlar",
        "demo": (
            "GÖSTERİM MODU: bu rapor sahte (mock) sağlayıcılarla üretilmiştir. "
            "Kaynaklar ve bulgular yapaydır; araştırma olarak atıf yapılamaz."
        ),
        "access_abstract": "yalnızca özet",
        "access_full_text": "tam metin",
        "preprint": "ön baskı",
    },
}

_SKIPPED_SECTION_HEADINGS = {
    "title",
    "başlık",
    "executive summary",
    "yönetici özeti",
    "references",
    "kaynakça",
}


def _labels(snapshot: ResearchSnapshot) -> dict[str, str]:
    return LABELS.get(snapshot.language.value, LABELS["en"])


def _require_report(snapshot: ResearchSnapshot) -> ResearchReport:
    if snapshot.report is None:
        raise ExportError(
            f"Research session {snapshot.research_id} has no generated report to export."
        )
    return snapshot.report


def _fmt_dt(value: datetime | None) -> str:
    if value is None:
        return "unknown"
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _has_section(report: ResearchReport, *keywords: str) -> bool:
    return any(
        any(k in section.heading.strip().lower() for k in keywords) for section in report.sections
    )


def redact_secrets(text: str, settings: Settings | None = None) -> str:
    """Replace any configured API key value that appears in ``text``."""
    return (settings or get_settings()).redact(text)


def _redacted_snapshot(snapshot: ResearchSnapshot, settings: Settings) -> ResearchSnapshot:
    secrets = settings.secret_values()
    if not secrets:
        return snapshot
    raw = snapshot.model_dump_json()
    if not any(secret in raw for secret in secrets):
        return snapshot
    logger.warning("Redacted configured secret values from export of %s", snapshot.research_id)
    for secret in secrets:
        raw = raw.replace(json.dumps(secret)[1:-1], "[REDACTED]")
    return ResearchSnapshot.model_validate_json(raw)


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _quality_lines_markdown(snapshot: ResearchSnapshot, labels: dict[str, str]) -> list[str]:
    lines = [f"## {labels['quality']}", "", f"_{labels['quality_note']}_", ""]
    feedback = snapshot.final_critic_feedback
    if feedback is not None:
        lines += [
            f"- **{labels['overall']}:** {feedback.overall_quality_score:.0f}/100",
            f"- **{labels['coverage']}:** {feedback.topic_coverage_score:.0f}/100",
            f"- **{labels['support']}:** {feedback.evidence_support_score:.0f}/100",
            f"- **{labels['diversity']}:** {feedback.source_diversity_score:.0f}/100",
        ]
    cv = snapshot.report.citation_validation if snapshot.report else None
    if cv is not None:
        verdict = labels["citations_valid"] if cv.is_valid else labels["citations_invalid"]
        lines.append(f"- **{labels['citations']}:** {verdict}")
        for warning in cv.warnings:
            lines.append(f"  - {warning}")
    if feedback is not None and (feedback.missing_subtopics or feedback.unsupported_claims):
        lines.append(f"- **{labels['unresolved']}:**")
        for item in feedback.missing_subtopics + feedback.unsupported_claims:
            lines.append(f"  - {item}")
    lines.append("")
    return lines


def export_markdown(snapshot: ResearchSnapshot, settings: Settings | None = None) -> str:
    """Render the report as Markdown with a metadata block and quality appendix."""
    cfg = settings or get_settings()
    snapshot = localize_snapshot(_redacted_snapshot(snapshot, cfg))
    report = _require_report(snapshot)
    labels = _labels(snapshot)

    body = report.markdown_content.strip() or f"# {report.title}\n\n{report.executive_summary}"
    lines = body.splitlines()
    if lines and lines[0].startswith("# "):
        title_line, rest = lines[0], lines[1:]
    else:
        title_line, rest = f"# {report.title}", lines

    meta = [
        "",
        f"> **{labels['query']}:** {snapshot.query}  ",
        f"> **{labels['research_id']}:** `{snapshot.research_id}`  ",
        f"> **{labels['generated']}:** {_fmt_dt(report.generated_at)}  ",
        f"> **{labels['depth']}:** {t(snapshot.depth.value, snapshot.language.value)} · **{labels['language']}:** "
        f"{labels['language_name']} · **{labels['model']}:** {snapshot.llm_provider}/{snapshot.model_name}  ",
        f"> **{labels['sources']}:** "
        + labels["sources_value"].format(
            web=len(snapshot.web_sources), academic=len(snapshot.academic_sources)
        ),
    ]
    if snapshot.is_demo:
        meta += [">", f"> **{labels['demo']}**"]
    meta.append("")

    parts = [title_line, *meta, *rest, "", *_quality_lines_markdown(snapshot, labels)]
    return "\n".join(parts).rstrip() + "\n"


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def export_json(snapshot: ResearchSnapshot, settings: Settings | None = None) -> str:
    """Render structured research results, sources, metrics and quality data as JSON."""
    cfg = settings or get_settings()
    snapshot = localize_snapshot(_redacted_snapshot(snapshot, cfg))
    report = _require_report(snapshot)
    data = snapshot.model_dump(mode="json")

    payload: dict[str, Any] = {
        "meta": {
            "schema_version": EXPORT_SCHEMA_VERSION,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "research_id": snapshot.research_id,
            "is_demo": snapshot.is_demo,
            "generator": "Searchentic",
        },
        "session": {
            key: data[key]
            for key in (
                "query",
                "objective",
                "depth",
                "language",
                "status",
                "architecture",
                "llm_provider",
                "model_name",
                "include_academic",
                "retry_count",
                "total_duration_sec",
                "created_at",
                "completed_at",
                "config",
            )
        },
        "plan": data["plan"],
        "report": data["report"],
        "sources": {
            "web": data["web_sources"],
            "academic": data["academic_sources"],
        },
        "evidence": data["evidence"],
        "analysis": data["analysis"],
        "quality": {
            "note": _labels(snapshot)["quality_note"],
            "assessment": data["quality_assessment"],
            "iterations": data["iterations"],
            "citation_validation": (
                report.citation_validation.model_dump(mode="json")
                if report.citation_validation
                else None
            ),
        },
        "agent_executions": data["agent_executions"],
        "api_usage": data["api_usage"],
        "error_logs": data["error_logs"],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------

_FONT_REGULAR = "Vera"
_FONT_BOLD = "Vera-Bold"
_FONT_ITALIC = "Vera-Italic"
_FONT_BOLD_ITALIC = "Vera-BoldItalic"
_FONTS_REGISTERED = False


def _register_fonts() -> None:
    """Register the bundled Unicode-capable Vera family once per process."""
    global _FONTS_REGISTERED  # noqa: PLW0603
    if _FONTS_REGISTERED:
        return
    fonts_dir = Path(reportlab.__file__).parent / "fonts"
    files = {
        _FONT_REGULAR: "Vera.ttf",
        _FONT_BOLD: "VeraBd.ttf",
        _FONT_ITALIC: "VeraIt.ttf",
        _FONT_BOLD_ITALIC: "VeraBI.ttf",
    }
    for name, filename in files.items():
        path = fonts_dir / filename
        if not path.exists():
            raise ExportError(f"Bundled ReportLab font not found: {path}")
        pdfmetrics.registerFont(TTFont(name, str(path)))
    pdfmetrics.registerFontFamily(
        _FONT_REGULAR,
        normal=_FONT_REGULAR,
        bold=_FONT_BOLD,
        italic=_FONT_ITALIC,
        boldItalic=_FONT_BOLD_ITALIC,
    )
    _FONTS_REGISTERED = True


def _styles() -> dict[str, ParagraphStyle]:
    ink = colors.HexColor("#1f2933")
    accent = colors.HexColor("#1f4e79")
    muted = colors.HexColor("#52606d")
    return {
        "title": ParagraphStyle(
            "RTitle", fontName=_FONT_BOLD, fontSize=20, leading=25, alignment=TA_LEFT,
            textColor=accent, spaceAfter=10,
        ),
        "h1": ParagraphStyle(
            "RH1", fontName=_FONT_BOLD, fontSize=14, leading=18, textColor=accent,
            spaceBefore=14, spaceAfter=6, keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "RH2", fontName=_FONT_BOLD, fontSize=11.5, leading=15, textColor=ink,
            spaceBefore=8, spaceAfter=4, keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "RBody", fontName=_FONT_REGULAR, fontSize=10, leading=14.5, textColor=ink,
            alignment=TA_JUSTIFY, spaceAfter=6,
        ),
        "bullet": ParagraphStyle(
            "RBullet", fontName=_FONT_REGULAR, fontSize=10, leading=14, textColor=ink,
            leftIndent=14, bulletIndent=3, spaceAfter=3, bulletFontName=_FONT_REGULAR,
        ),
        "meta": ParagraphStyle(
            "RMeta", fontName=_FONT_REGULAR, fontSize=8.5, leading=11.5, textColor=muted,
        ),
        "meta_key": ParagraphStyle(
            "RMetaKey", fontName=_FONT_BOLD, fontSize=8.5, leading=11.5, textColor=muted,
        ),
        "note": ParagraphStyle(
            "RNote", fontName=_FONT_ITALIC, fontSize=8.5, leading=12, textColor=muted,
            spaceAfter=6,
        ),
        "demo": ParagraphStyle(
            "RDemo", fontName=_FONT_BOLD, fontSize=9, leading=12.5,
            textColor=colors.HexColor("#8a2c0d"), backColor=colors.HexColor("#fdebd3"),
            borderPadding=6, spaceBefore=6, spaceAfter=10,
        ),
        "reference": ParagraphStyle(
            "RRef", fontName=_FONT_REGULAR, fontSize=8.5, leading=12, textColor=ink,
            leftIndent=22, firstLineIndent=-22, spaceAfter=4,
        ),
        "center": ParagraphStyle(
            "RCenter", fontName=_FONT_REGULAR, fontSize=8, alignment=TA_CENTER,
        ),
    }


_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_ITALIC_RE = re.compile(r"(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\w*])")
_CODE_RE = re.compile(r"`([^`]+)`")
_BULLET_RE = re.compile(r"^\s*[-*•]\s+(.*)$")
_NUMBERED_RE = re.compile(r"^\s*(\d+)[.)]\s+(.*)$")


def _inline(text: str) -> str:
    """Convert a small, safe subset of inline Markdown into ReportLab paragraph markup."""
    escaped = _xml_escape(text)
    escaped = _LINK_RE.sub(lambda m: f'<a href="{m.group(2)}" color="#1f4e79">{m.group(1)}</a>', escaped)
    escaped = _BOLD_RE.sub(lambda m: f"<b>{m.group(1) or m.group(2)}</b>", escaped)
    escaped = _ITALIC_RE.sub(lambda m: f"<i>{m.group(1)}</i>", escaped)
    escaped = _CODE_RE.sub(lambda m: m.group(1), escaped)
    return escaped


def _markdown_blocks(content: str, styles: dict[str, ParagraphStyle]) -> list[Any]:
    """Render paragraphs, sub-headings, bullet and numbered lists from section Markdown."""
    flowables: list[Any] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            flowables.append(Paragraph(_inline(" ".join(paragraph)), styles["body"]))
            paragraph.clear()

    for raw in content.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        if stripped.startswith("#"):
            flush()
            flowables.append(Paragraph(_inline(stripped.lstrip("#").strip()), styles["h2"]))
            continue
        if re.fullmatch(r"[-*_]{3,}", stripped):
            flush()
            flowables.append(HRFlowable(width="100%", thickness=0.4, color=colors.lightgrey))
            continue
        bullet = _BULLET_RE.match(line)
        if bullet:
            flush()
            flowables.append(Paragraph(_inline(bullet.group(1)), styles["bullet"], bulletText="•"))
            continue
        numbered = _NUMBERED_RE.match(line)
        if numbered:
            flush()
            flowables.append(
                Paragraph(_inline(numbered.group(2)), styles["bullet"], bulletText=f"{numbered.group(1)}.")
            )
            continue
        paragraph.append(stripped)
    flush()
    return flowables


def _reference_markup(entry: BibliographyEntry, labels: dict[str, str]) -> str:
    parts = [f"[{entry.citation_number}]&nbsp;&nbsp;"]
    if entry.authors:
        parts.append(_xml_escape(", ".join(entry.authors)) + ". ")
    parts.append(f"<i>{_xml_escape(entry.title)}</i>")
    if entry.published_date:
        parts.append(f" ({_xml_escape(entry.published_date)})")
    tags: list[str] = []
    if entry.source_type == "preprint":
        tags.append(labels["preprint"])
    if entry.access_level:
        tags.append(labels.get(f"access_{entry.access_level}", entry.access_level))
    if tags:
        parts.append(f" [{_xml_escape(', '.join(tags))}]")
    url = _xml_escape(entry.url, {'"': "&quot;"})
    parts.append(f'. <a href="{url}" color="#1f4e79">{_xml_escape(entry.url)}</a>')
    return "".join(parts)


def _numbered_canvas_class(footer_left: str, page_template: str, header_right: str) -> type:
    """Canvas that defers page drawing so each footer can show 'Page X of Y'."""

    class _NumberedCanvas(rl_canvas.Canvas):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._saved_pages: list[dict[str, Any]] = []

        def showPage(self) -> None:  # noqa: N802 (ReportLab API)
            self._saved_pages.append(dict(self.__dict__))
            self._startPage()

        def save(self) -> None:
            total = len(self._saved_pages)
            for state in self._saved_pages:
                self.__dict__.update(state)
                self._draw_decorations(total)
                super().showPage()
            super().save()

        def _draw_decorations(self, total: int) -> None:
            width, height = self._pagesize
            self.saveState()
            self.setStrokeColor(colors.HexColor("#d9e2ec"))
            self.setLineWidth(0.5)
            self.line(2 * cm, 1.6 * cm, width - 2 * cm, 1.6 * cm)
            self.setFont(_FONT_REGULAR, 7.5)
            self.setFillColor(colors.HexColor("#52606d"))
            self.drawString(2 * cm, 1.1 * cm, footer_left)
            self.drawRightString(
                width - 2 * cm,
                1.1 * cm,
                page_template.format(page=self._pageNumber, total=total),
            )
            self.drawRightString(width - 2 * cm, height - 1.3 * cm, header_right)
            self.restoreState()

    return _NumberedCanvas


def _meta_table(snapshot: ResearchSnapshot, report: ResearchReport, labels: dict[str, str], styles: dict[str, ParagraphStyle]) -> Table:
    rows = [
        (labels["query"], snapshot.query),
        (labels["generated"], _fmt_dt(report.generated_at)),
        (labels["research_id"], snapshot.research_id),
        (
            labels["depth"],
            f"{t(snapshot.depth.value, snapshot.language.value)} · {labels['language']}: {labels['language_name']}",
        ),
        (labels["model"], f"{snapshot.llm_provider} / {snapshot.model_name}"),
        (
            labels["sources"],
            labels["sources_value"].format(
                web=len(snapshot.web_sources), academic=len(snapshot.academic_sources)
            ),
        ),
        (labels["iterations"], str(snapshot.retry_count)),
    ]
    data = [
        [Paragraph(_xml_escape(k), styles["meta_key"]), Paragraph(_xml_escape(v), styles["meta"])]
        for k, v in rows
    ]
    table = Table(data, colWidths=[4.2 * cm, None], hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    return table


def _pdf_story(snapshot: ResearchSnapshot, styles: dict[str, ParagraphStyle]) -> list[Any]:
    report = _require_report(snapshot)
    labels = _labels(snapshot)
    story: list[Any] = [
        Paragraph(_inline(report.title), styles["title"]),
        _meta_table(snapshot, report, labels, styles),
    ]
    if snapshot.is_demo:
        story.append(Paragraph(_xml_escape(labels["demo"]), styles["demo"]))
    story += [
        Spacer(1, 0.3 * cm),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#1f4e79")),
        Paragraph(_xml_escape(labels["executive_summary"]), styles["h1"]),
        *_markdown_blocks(report.executive_summary, styles),
    ]

    if report.key_findings and not _has_section(report, "key finding", "bulgu"):
        story.append(Paragraph(_xml_escape(labels["key_findings"]), styles["h1"]))
        story += [
            Paragraph(_inline(item), styles["bullet"], bulletText="•") for item in report.key_findings
        ]

    for section in report.sections:
        if section.heading.strip().lower() in _SKIPPED_SECTION_HEADINGS:
            continue
        story.append(Paragraph(_inline(section.heading), styles["h1"]))
        story += _markdown_blocks(section.content, styles)

    if report.limitations and not _has_section(report, "limitation", "sınırlama"):
        story.append(Paragraph(_xml_escape(labels["limitations"]), styles["h1"]))
        story += [
            Paragraph(_inline(item), styles["bullet"], bulletText="•") for item in report.limitations
        ]

    story.append(Paragraph(_xml_escape(labels["references"]), styles["h1"]))
    if report.bibliography:
        story += [
            Paragraph(_reference_markup(entry, labels), styles["reference"])
            for entry in sorted(report.bibliography, key=lambda e: e.citation_number)
        ]
    else:
        story.append(Paragraph(_xml_escape(labels["no_references"]), styles["body"]))

    quality: list[Any] = [
        Paragraph(_xml_escape(labels["quality"]), styles["h1"]),
        Paragraph(_xml_escape(labels["quality_note"]), styles["note"]),
    ]
    feedback = snapshot.final_critic_feedback
    if feedback is not None:
        for key, value in (
            ("overall", feedback.overall_quality_score),
            ("coverage", feedback.topic_coverage_score),
            ("support", feedback.evidence_support_score),
            ("diversity", feedback.source_diversity_score),
        ):
            quality.append(
                Paragraph(f"<b>{_xml_escape(labels[key])}:</b> {value:.0f}/100", styles["bullet"], bulletText="•")
            )
    cv = report.citation_validation
    if cv is not None:
        verdict = labels["citations_valid"] if cv.is_valid else labels["citations_invalid"]
        quality.append(
            Paragraph(f"<b>{_xml_escape(labels['citations'])}:</b> {_xml_escape(verdict)}", styles["bullet"], bulletText="•")
        )
        quality += [Paragraph(_inline(w), styles["note"]) for w in cv.warnings]
    story.append(KeepTogether(quality))
    return story


def export_pdf(snapshot: ResearchSnapshot, settings: Settings | None = None) -> bytes:
    """Render a paginated, Unicode-safe PDF report and return its bytes."""
    cfg = settings or get_settings()
    snapshot = localize_snapshot(_redacted_snapshot(snapshot, cfg))
    report = _require_report(snapshot)
    labels = _labels(snapshot)
    _register_fonts()

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2.2 * cm,
        title=report.title,
        author="Searchentic",
        subject=snapshot.query[:200],
        creator="Searchentic (ReportLab)",
    )
    short_title = report.title if len(report.title) <= 70 else report.title[:67] + "..."
    canvas_cls = _numbered_canvas_class(
        footer_left=f"Searchentic · {short_title}",
        page_template=labels["page"],
        header_right=f"{labels['generated']}: {_fmt_dt(report.generated_at)}",
    )
    doc.build(_pdf_story(snapshot, _styles()), canvasmaker=canvas_cls)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Facade
# ---------------------------------------------------------------------------


class ExportService:
    """Facade over all export formats, with optional persistence to the reports directory."""

    def __init__(self, output_dir: Path | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.output_dir = Path(output_dir or self.settings.reports_dir)

    def to_markdown(self, snapshot: ResearchSnapshot) -> str:
        return export_markdown(snapshot, self.settings)

    def to_json(self, snapshot: ResearchSnapshot) -> str:
        return export_json(snapshot, self.settings)

    def to_pdf(self, snapshot: ResearchSnapshot) -> bytes:
        return export_pdf(snapshot, self.settings)

    def render(self, snapshot: ResearchSnapshot, fmt: ExportFormat | str) -> bytes:
        """Render ``snapshot`` in ``fmt`` and return the document as bytes (UTF-8 for text)."""
        fmt = ExportFormat(fmt)
        if fmt is ExportFormat.PDF:
            return self.to_pdf(snapshot)
        if fmt is ExportFormat.JSON:
            return self.to_json(snapshot).encode("utf-8")
        return self.to_markdown(snapshot).encode("utf-8")

    @staticmethod
    def filename(snapshot: ResearchSnapshot, fmt: ExportFormat | str) -> str:
        return f"report_{snapshot.research_id}.{ExportFormat(fmt).value}"

    def save(self, snapshot: ResearchSnapshot, fmt: ExportFormat | str) -> Path:
        """Render and write the export into the output directory; return its path."""
        fmt = ExportFormat(fmt)
        content = self.render(snapshot, fmt)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / self.filename(snapshot, fmt)
        path.write_bytes(content)
        logger.info("Exported %s report to %s", fmt.value, path)
        return path

"""Results view for one research session (used by the Research, Results and History pages)."""

from __future__ import annotations

import re
from collections.abc import Callable

import streamlit as st

from models.session import STOPPED_MESSAGE, ResearchSnapshot, SessionStatus
from services.export_service import ExportError, ExportFormat, ExportService
from services.report_service import ReportService
from tools.localization import localize_snapshot, t, translate_message
from tools.source_validator import SourceValidator
from ui.components import charts
from ui.components.layout import why
from ui.components.agent_panel import render_cards, state_from_executions
from ui.components.resume import resume_button

STATUS_BADGE = {
    SessionStatus.COMPLETED: ("Completed", "green", ":material/check_circle:"),
    SessionStatus.FAILED: ("Failed", "red", ":material/error:"),
    SessionStatus.RUNNING: ("Running / interrupted", "blue", ":material/progress_activity:"),
    SessionStatus.PENDING: ("Pending", "gray", ":material/schedule:"),
}


def status_badge(status: SessionStatus, stopped_by_user: bool = False) -> tuple[str, str, str]:
    """(label, color, icon); a run ended by the user is not shown as a failure."""
    return ("Stopped", "orange", ":material/stop_circle:") if stopped_by_user else STATUS_BADGE[status]


# relevance_note of excerpts kept as retrieved because the LLM could not process them
_RAW_EXCERPT_NOTES = ("snippet", "fallback")


def _translator(snapshot: ResearchSnapshot) -> Callable[[str], str]:
    """Return a function that gives a fixed text in the report language of this session."""
    language = snapshot.language.value
    return lambda text: t(text, language)


_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\](?!\()")
_REFERENCE_HEADINGS = ("## references", "## kaynakça")


def link_citations(markdown: str, bibliography: list) -> str:
    """Turn inline [n] / [1, 2] citations into links to the cited source (body only)."""
    urls = {entry.citation_number: entry.url for entry in bibliography}
    lower = markdown.lower()
    cut = min((lower.find(h) for h in _REFERENCE_HEADINGS if h in lower), default=len(markdown))
    body, refs = markdown[:cut], markdown[cut:]

    def repl(match: re.Match) -> str:
        parts = []
        for token in match.group(1).split(","):
            n = int(token.strip())
            parts.append(f"[{n}]({urls[n]})" if n in urls else str(n))
        return "\\[" + ", ".join(parts) + "\\]"

    return _CITATION_RE.sub(repl, body) + refs


def primary_error(errors: list[str]) -> str:
    """The most relevant error: an agent/provider failure first, otherwise the first entry."""
    for keywords in (
        ("rejected the request", "quota exhausted"),
        ("PlannerAgent", "WriterAgent", "SingleResearchAgent"),
        ("Workflow",),
    ):
        for err in errors:
            if any(k in err for k in keywords):
                return err[:600]
    return errors[0][:600] if errors else "No error details were recorded."


@st.cache_data(show_spinner=False, max_entries=32)
def _render_export(snapshot_json: str, fmt: str) -> bytes:
    snapshot = ResearchSnapshot.model_validate_json(snapshot_json)
    return ExportService().render(snapshot, ExportFormat(fmt))


def render_header(snapshot: ResearchSnapshot, original: ResearchSnapshot) -> None:
    tr = _translator(snapshot)
    report = snapshot.report
    st.subheader(report.title if report else snapshot.query)
    badges = st.container(horizontal=True)
    with badges:
        label, color, icon = status_badge(snapshot.status, snapshot.stopped_by_user)
        st.badge(tr(label), icon=icon, color=color)
        st.badge(tr(f"{snapshot.depth.value.title()} mode"), icon=":material/tune:", color="gray")
        st.badge("Türkçe" if snapshot.language.value == "tr" else "English", icon=":material/translate:", color="gray")
        if report and report.citation_validation:
            if report.citation_validation.is_valid:
                st.badge(tr("Citations structurally valid"), icon=":material/verified:", color="green")
            else:
                st.badge(tr("Citation issues detected"), icon=":material/report:", color="red")
        if snapshot.is_demo:
            st.badge(tr("Demo data (mock providers)"), icon=":material/science:", color="orange")
        if snapshot.architecture.value == "single_agent":
            st.badge(tr("System A: single agent"), icon=":material/person:", color="violet")
    st.caption(
        f"{tr('Question')}: {snapshot.query} · ID `{snapshot.research_id}` · "
        f"{snapshot.created_at.astimezone():%Y-%m-%d %H:%M} · {snapshot.llm_provider}/{snapshot.model_name}"
    )

    feedback = snapshot.final_critic_feedback
    tiles = [
        (tr("Web sources"), str(len(snapshot.web_sources)), "Tavily"),
        (tr("Academic papers"), str(len(snapshot.academic_sources)), tr("arXiv, abstract level")),
        (tr("Evidence excerpts"), str(len(snapshot.evidence)), tr("linked to sources")),
        (tr("Refinements"), str(snapshot.retry_count), tr("requested by Critic")),
        (tr("Duration"), f"{snapshot.total_duration_sec or 0:.0f}s", f"{snapshot.api_usage.total_api_calls} {tr('API calls')}"),
        (tr("Critic score"), f"{feedback.overall_quality_score:.0f}" if feedback else tr("n/a"), tr("heuristic, out of 100")),
    ]
    # lang="tr" makes the CSS uppercase of the labels use the Turkish dotted capital (AKADEMİK)
    lang_attr = ' lang="tr"' if snapshot.language.value == "tr" else ""
    st.html(
        f'<div class="rai-stats"{lang_attr}>'
        + "".join(
            f'<div class="rai-stat"><div class="s-label">{label}</div>'
            f'<div class="s-value">{value}</div><div class="s-note">{note}</div></div>'
            for label, value, note in tiles
        )
        + "</div>"
    )

    if snapshot.is_demo:
        st.info(
            tr("This session was produced with mock providers. Sources and findings are synthetic "
               "and must not be cited as research."),
            icon=":material/science:",
        )
    if original.stopped_by_user:
        st.info(
            tr("You stopped this research before the report was written. The sources and evidence collected "
               "until then are in the tabs below."),
            icon=":material/stop_circle:",
        )
    elif snapshot.status == SessionStatus.FAILED:
        # The cause is recognised by its English keywords, so it is read before translation
        cause = primary_error(original.error_logs)
        st.error(f"**{tr('The research failed.')}** {translate_message(cause, snapshot.language.value)}", icon=":material/error:")
        if "rejected the request" in cause or "LLM_MODEL" in cause:
            st.info(
                tr("This is a configuration problem: open **Settings**, use **Test connection** and "
                   "**List available models**, then pick a model your API key can use."),
                icon=":material/tune:",
            )
        elif "quota exhausted" in cause:
            st.info(
                tr("The LLM provider's usage quota is used up (free-tier keys have a small daily request "
                   "limit per model; one multi-agent run makes about 6-8 requests). Wait for the reset "
                   "shown above, pick another model in **Settings** (each model has its own quota), or "
                   "enable billing for your API key."),
                icon=":material/hourglass_top:",
            )
    if original.can_resume:
        resume_button(original.research_id, key=f"resume_{original.research_id}", language=snapshot.language.value)
    if snapshot.error_logs:
        with st.expander(f"{tr('Warnings and errors')} ({len(snapshot.error_logs)})", icon=":material/warning:"):
            for err in snapshot.error_logs:
                st.warning(err)


def _render_report_tab(snapshot: ResearchSnapshot) -> None:
    tr = _translator(snapshot)
    why(tr("The final answer. Every [n] is a link to the source it came from, so any sentence can be checked."), tr("Why this?"))
    if snapshot.report is None:
        if STOPPED_MESSAGE in snapshot.error_logs or translate_message(STOPPED_MESSAGE, "tr") in snapshot.error_logs:
            st.info(tr("No report: this research was stopped before the Writer started."))
        else:
            st.error(tr("No report was generated for this session. See warnings above."))
        return
    with st.container(border=True):
        # Rendered as Markdown only: Streamlit does not execute HTML from model output here.
        # The title is already shown in the header, so the leading "# Title" line is skipped.
        lines = snapshot.report.markdown_content.splitlines()
        if lines and lines[0].startswith("# "):
            lines = lines[1:]
        st.markdown(link_citations("\n".join(lines), snapshot.report.bibliography))


def _render_findings_tab(snapshot: ResearchSnapshot) -> None:
    tr = _translator(snapshot)
    why(tr("The short version: the main findings, where sources disagree, and what the evidence could not answer."), tr("Why this?"))
    report = snapshot.report
    if report is None:
        st.info(tr("No findings available."))
        return
    st.markdown(f"#### {tr('Executive summary')}")
    st.write(report.executive_summary)
    left, right = st.columns(2)
    with left:
        st.markdown(f"#### {tr('Key findings')}")
        for item in report.key_findings or [tr("None reported.")]:
            st.markdown(f"- {item}")
        st.markdown(f"#### {tr('Contradictory findings')}")
        contradictions = list(report.contradictory_findings)
        if snapshot.analysis:
            contradictions += [
                f"{c.topic}: {c.viewpoint_a} {c.source_ids_a} {tr('vs')} {c.viewpoint_b} {c.source_ids_b}"
                for c in snapshot.analysis.contradictions
            ]
        for item in contradictions or [tr("No contradictions were identified in the retrieved evidence.")]:
            st.markdown(f"- {item}")
    with right:
        st.markdown(f"#### {tr('Limitations and research gaps')}")
        for item in report.limitations or [tr("None reported.")]:
            st.markdown(f"- {item}")
        feedback = snapshot.final_critic_feedback
        if feedback and (feedback.unsupported_claims or feedback.missing_subtopics):
            st.markdown(f"#### {tr('Unresolved Critic issues')}")
            for item in feedback.missing_subtopics:
                st.markdown(f"- {tr('Missing subtopic')}: {item}")
            for item in feedback.unsupported_claims:
                st.markdown(f"- {tr('Unsupported claim')}: {item}")


def _render_sources_tab(snapshot: ResearchSnapshot) -> None:
    tr = _translator(snapshot)
    why(tr("Everything the agents read, with the exact excerpts used as evidence. Missing authors or dates stay unknown instead of being invented."), tr("Why this?"))
    if snapshot.total_sources == 0:
        st.info(tr("No sources were retrieved for this session."))
        return
    kind = st.segmented_control(
        tr("Show"), ["All", "Web", "Academic"], default="All", format_func=tr, key=f"src_filter_{snapshot.research_id}"
    )
    citation_numbers = {
        b.source_id: b.citation_number for b in (snapshot.report.bibliography if snapshot.report else [])
    }

    if kind in ("All", "Web", None):
        for src in sorted(snapshot.web_sources, key=lambda s: -s.relevance_score):
            ref = f"[{citation_numbers[src.source_id]}] " if src.source_id in citation_numbers else ""
            with st.expander(f"{ref}{src.title}", icon=":material/public:"):
                st.markdown(f"[{src.url}]({src.url})")
                st.caption(
                    f"`{src.source_id}` · {tr(src.source_type.value)} · {tr('domain')} {src.domain or tr('unknown')} · "
                    f"{tr('published')} {src.published_date or tr('unknown')} · {tr('author')} {src.author or tr('unknown')} · "
                    f"{tr('relevance')} {src.relevance_score:.2f}"
                )
                _render_evidence(snapshot, src.source_id, src.relevant_evidence)

    if kind in ("All", "Academic", None):
        for paper in sorted(snapshot.academic_sources, key=lambda p: -p.relevance_score):
            ref = f"[{citation_numbers[paper.source_id]}] " if paper.source_id in citation_numbers else ""
            with st.expander(f"{ref}{paper.paper_title}", icon=":material/school:"):
                st.markdown(f"[{paper.paper_url}]({paper.paper_url})" + (f" · [PDF]({paper.pdf_url})" if paper.pdf_url else ""))
                st.caption(
                    f"`{paper.source_id}` · {', '.join(paper.authors) or tr('authors unknown')} · "
                    f"{paper.publication_year or tr('year unknown')} · DOI {paper.doi or tr('unknown')} · "
                    f"{paper.provider} · {tr('access')}: {tr(paper.access_level.value)}"
                    + (f" · {tr('preprint (not necessarily peer-reviewed)')}" if paper.is_preprint else "")
                )
                if paper.abstract and snapshot.language.value == "tr":
                    # The Turkish findings come first; the paper's own (English) abstract is one click away
                    _render_evidence(snapshot, paper.source_id, paper.relevant_findings)
                    with st.popover(tr("Original abstract"), icon=":material/translate:"):
                        st.markdown(paper.abstract)
                else:
                    if paper.abstract:
                        st.markdown(f"**Abstract.** {paper.abstract}")
                    _render_evidence(snapshot, paper.source_id, paper.relevant_findings)


def _render_evidence(snapshot: ResearchSnapshot, source_id: str, fallback: str) -> None:
    tr = _translator(snapshot)
    excerpts = snapshot.evidence_for(source_id)
    if excerpts:
        st.markdown(f"**{tr('Evidence excerpts')}**")
        for ev in excerpts:
            st.markdown(f"> {ev.excerpt}")
            note = ""
            if snapshot.language.value == "tr" and any(k in ev.relevance_note.lower() for k in _RAW_EXCERPT_NOTES):
                note = f" · {tr('original-language excerpt (could not be translated)')}"
            st.caption(
                f"{ev.evidence_id} · {tr('subtopic')}: {tr(ev.subtopic)} · {tr('confidence')} {ev.confidence:.2f}{note}"
            )
    elif fallback:
        st.markdown(f"**{tr('Extracted evidence.')}** {fallback}")


def _render_quality_tab(snapshot: ResearchSnapshot) -> None:
    tr = _translator(snapshot)
    why(tr("Two kinds of checks: the Critic's judgment (an AI opinion, a heuristic score) and citation checks done by code (facts)."), tr("Why this?"))
    st.caption(
        tr("Critic scores are heuristic LLM assessments. Citation checks below are deterministic "
           "and verify structure (IDs, numbers, stored metadata), not factual accuracy.")
    )
    feedback = snapshot.final_critic_feedback
    left, right = st.columns(2)
    with left:
        st.markdown(f"#### {tr('Critic assessment (heuristic)')}")
        if feedback:
            cols = st.columns(2)
            cols[0].metric(tr("Topic coverage"), f"{feedback.topic_coverage_score:.0f}")
            cols[1].metric(tr("Evidence support"), f"{feedback.evidence_support_score:.0f}")
            cols = st.columns(2)
            cols[0].metric(tr("Source diversity"), f"{feedback.source_diversity_score:.0f}")
            cols[1].metric(tr("Approved"), tr("Yes") if feedback.approved else tr("No"))
            if feedback.rationale:
                st.caption(feedback.rationale)
        else:
            st.info(tr("No Critic assessment recorded."))
        if len(snapshot.iterations) >= 1:
            st.plotly_chart(
                charts.quality_by_iteration(
                    [it.iteration for it in snapshot.iterations],
                    [it.overall_quality_score for it in snapshot.iterations],
                    language=snapshot.language.value,
                ),
                key=f"quality_{snapshot.research_id}",
            )
    with right:
        st.markdown(f"#### {tr('Citation validation (deterministic)')}")
        result = ReportService.validate_citations(snapshot)
        if result is None:
            st.info(tr("No report to validate."))
        else:
            (st.success if result.is_valid else st.error)(
                tr("Citations are structurally valid.") if result.is_valid else tr("Citation problems found.")
            )
            st.caption(f"{tr('Cited numbers')}: {result.cited_numbers or tr('none')}")
            for warning in result.warnings:
                st.warning(translate_message(warning, snapshot.language.value))

    # Week 6 (SENG 481): TF-IDF + cosine similarity, shown full width so long subtopics stay readable
    subtopics = snapshot.plan.subtopics if snapshot.plan else []
    if subtopics:
        st.markdown(f"#### {tr('Lexical subtopic coverage (TF-IDF cosine)')}")
        validation = SourceValidator().validate(
            snapshot.web_sources, snapshot.academic_sources, snapshot.evidence, snapshot.analysis, subtopics=subtopics
        )
        st.caption(
            tr("Best cosine similarity between each planned subtopic and the collected sources/evidence. "
               "It measures word overlap only (synonyms score low), so it is a signal, not a verdict.")
        )
        st.plotly_chart(
            charts.horizontal_bar(
                list(validation.subtopic_coverage.keys()),
                list(validation.subtopic_coverage.values()),
                unit=tr("cosine"),
                x_title=tr("TF-IDF cosine similarity"),
                x_range=(0, 1),
            ),
            key=f"coverage_{snapshot.research_id}",
        )
        if validation.near_duplicate_sources:
            st.warning(f"{tr('Near-duplicate sources (cosine ≥ 0.9)')}: {validation.near_duplicate_sources}")


def _render_agents_tab(snapshot: ResearchSnapshot) -> None:
    tr = _translator(snapshot)
    why(tr("Proof of teamwork: which agent did what and how long it took. Web and Academic bars overlap because they run in parallel."), tr("Why this?"))
    render_cards(state_from_executions(snapshot.agent_executions, snapshot.include_academic), snapshot.language.value)
    if snapshot.agent_executions:
        st.markdown(f"#### {tr('Execution timeline')}")
        st.plotly_chart(charts.execution_timeline(snapshot.agent_executions, snapshot.language.value), key=f"timeline_{snapshot.research_id}")
        st.dataframe(
            [
                {
                    tr("agent"): tr(charts.AGENT_LABELS.get(r.agent_name.value, r.agent_name.value)),
                    tr("iteration"): r.iteration,
                    tr("status"): tr(r.status.value),
                    tr("duration (s)"): round(r.duration_seconds, 3),
                    tr("sources"): r.sources_collected,
                    tr("tokens"): r.tokens_used,
                    tr("summary"): r.output_summary,
                }
                for r in snapshot.agent_executions
            ],
            hide_index=True,
        )
    usage = snapshot.api_usage
    st.caption(
        f"{tr('API usage')}: {usage.llm_calls} {tr('LLM calls')}, {usage.web_search_calls} {tr('web searches')}, "
        f"{usage.academic_search_calls} {tr('academic searches')} · {tr('tokens')}: "
        f"{usage.total_tokens if usage.total_tokens else tr('not reported by provider')}"
        + (f" · {tr('estimated cost')} ${usage.estimated_cost_usd:.4f}" if usage.estimated_cost_usd is not None else "")
    )


def _render_export_tab(snapshot: ResearchSnapshot) -> None:
    tr = _translator(snapshot)
    why(tr("Take the report with you: PDF to read or submit, Markdown to edit, JSON for further analysis."), tr("Why this?"))
    if snapshot.report is None:
        st.info(tr("Exports are available once a report has been generated."))
        return
    payload = snapshot.model_dump_json()
    cols = st.columns(3)
    for column, fmt, label in zip(
        cols,
        (ExportFormat.PDF, ExportFormat.MARKDOWN, ExportFormat.JSON),
        ("PDF report", "Markdown", "JSON (structured data)"),
        strict=True,
    ):
        try:
            data = _render_export(payload, fmt.value)
        except ExportError as exc:
            column.error(str(exc))
            continue
        column.download_button(
            tr(f"Download {label}"),
            data=data,
            file_name=ExportService.filename(snapshot, fmt),
            mime=fmt.mime_type,
            icon=":material/download:",
            key=f"dl_{fmt.value}_{snapshot.research_id}",
            on_click="ignore",
            width="stretch",
        )
    st.caption(tr("JSON contains sources, evidence, agent metrics and quality data. API keys are never included."))


def render_snapshot(snapshot: ResearchSnapshot) -> None:
    """Full results view with tabs, entirely in the report language of the session."""
    original = snapshot
    snapshot = localize_snapshot(original)
    tr = _translator(snapshot)
    render_header(snapshot, original)
    tabs = st.tabs([tr(name) for name in ("Report", "Findings", "Sources", "Quality", "Agents", "Export")])
    with tabs[0]:
        _render_report_tab(snapshot)
    with tabs[1]:
        _render_findings_tab(snapshot)
    with tabs[2]:
        _render_sources_tab(snapshot)
    with tabs[3]:
        _render_quality_tab(snapshot)
    with tabs[4]:
        _render_agents_tab(snapshot)
    with tabs[5]:
        _render_export_tab(snapshot)

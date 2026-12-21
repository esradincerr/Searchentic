"""Research history: search, open, download and delete stored sessions."""

from __future__ import annotations

import streamlit as st

from models.session import SessionStatus
from services.export_service import ExportError, ExportFormat, ExportService
from services.report_service import ReportService
from ui.components.layout import page_header
from ui.components.results import status_badge
from ui.components.resume import resume_button
from ui.state import CURRENT_RESEARCH_KEY, LAST_SNAPSHOT_KEY, open_research

service = ReportService()

page_header("Library", "Research history", "Every research run is stored in the local SQLite database, including failed runs.")


def _export_bytes(research_id: str, fmt: ExportFormat) -> bytes:
    snapshot = service.get_snapshot(research_id)
    if snapshot is None:
        raise ExportError(f"Research session {research_id} no longer exists.")
    return ExportService().render(snapshot, fmt)


@st.dialog("Delete research session?")
def confirm_delete(research_id: str, query: str) -> None:
    st.write(f"**{query}**")
    st.warning(
        "This permanently deletes the session, its sources, evidence, report, agent telemetry "
        "and any exported files in the reports folder. This cannot be undone.",
        icon=":material/delete_forever:",
    )
    left, right = st.columns(2)
    if left.button("Delete permanently", type="primary", icon=":material/delete:"):
        service.delete_session(research_id)
        for key in (CURRENT_RESEARCH_KEY,):
            if st.session_state.get(key) == research_id:
                st.session_state.pop(key)
        last = st.session_state.get(LAST_SNAPSHOT_KEY)
        if last is not None and last.research_id == research_id:
            st.session_state.pop(LAST_SNAPSHOT_KEY)
        st.rerun()
    if right.button("Cancel"):
        st.rerun()


# Step 1: search and filter controls (one row)
c1, c2 = st.columns([3, 1])
search = c1.text_input("Search", placeholder="Search questions, objectives and report titles", label_visibility="collapsed")
status_choice = c2.selectbox(
    "Status", ["All statuses", "completed", "failed", "running"], label_visibility="collapsed"
)
status = None if status_choice == "All statuses" else SessionStatus(status_choice)

sessions = service.list_history(search=search or None, status=status, limit=100)
total = service.count_sessions()
st.caption(f"Showing {len(sessions)} of {total} session(s).")

if not sessions:
    st.info("No research sessions match. Run a new research to populate the history.", icon=":material/search_off:")
    st.page_link("ui/pages/research.py", label="Start a new research", icon=":material/travel_explore:")
    st.stop()

# Step 2: one card per session with open / download / delete actions
for summary in sessions:
    with st.container(border=True):
        info, actions = st.columns([5, 2], vertical_alignment="center")
        with info:
            st.markdown(f"**{summary.report_title or summary.query}**")
            badges = st.container(horizontal=True)
            with badges:
                label, color, icon = status_badge(summary.status, summary.stopped_by_user)
                st.badge(label, icon=icon, color=color)
                st.badge(summary.depth.value.title(), color="gray")
                st.badge("TR" if summary.language.value == "tr" else "EN", color="gray")
                if summary.is_demo:
                    st.badge("Demo", icon=":material/science:", color="orange")
                if summary.architecture.value == "single_agent":
                    st.badge("Single agent (benchmark)", icon=":material/person:", color="violet")
                if summary.citations_valid is False:
                    st.badge("Citation issues", icon=":material/report:", color="red")
            quality = f" · Critic {summary.overall_quality_score:.0f}/100 (heuristic)" if summary.overall_quality_score is not None else ""
            st.caption(
                f"{summary.created_at.astimezone():%Y-%m-%d %H:%M} · {summary.web_source_count} web + "
                f"{summary.academic_source_count} academic sources · {summary.retry_count} refinement(s) · "
                f"{summary.total_duration_sec or 0:.1f}s{quality} · `{summary.llm_provider}/{summary.model_name}`"
            )
            if summary.report_title:
                st.caption(f"Question: {summary.query}")
        with actions:
            row = st.container(horizontal=True, horizontal_alignment="right")
            with row:
                if st.button("Open", key=f"open_{summary.research_id}", icon=":material/open_in_new:"):
                    open_research(summary.research_id)
                    st.switch_page("ui/pages/results.py")
                if summary.can_resume:
                    resume_button(summary.research_id, key=f"resume_{summary.research_id}")
                with st.popover("Download", icon=":material/download:", disabled=summary.report_title is None):
                    for fmt in (ExportFormat.PDF, ExportFormat.MARKDOWN, ExportFormat.JSON):
                        # data is a callable: the export is rendered only when the button is clicked
                        st.download_button(
                            fmt.value.upper(),
                            data=lambda rid=summary.research_id, f=fmt: _export_bytes(rid, f),
                            file_name=f"report_{summary.research_id}.{fmt.value}",
                            mime=fmt.mime_type,
                            key=f"hdl_{fmt.value}_{summary.research_id}",
                            on_click="ignore",
                        )
                if st.button("Delete", key=f"del_{summary.research_id}", icon=":material/delete:", type="tertiary"):
                    confirm_delete(summary.research_id, summary.query)

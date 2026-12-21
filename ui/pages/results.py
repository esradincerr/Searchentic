"""Results page: full view of the selected research session (latest run or opened from History)."""

from __future__ import annotations

import streamlit as st

from services.report_service import ReportService
from tools.localization import t
from ui.components.layout import page_header
from ui.components.results import render_snapshot
from ui.state import CURRENT_RESEARCH_KEY, LAST_SNAPSHOT_KEY

header = st.container()  # filled once the language of the opened session is known

research_id = st.session_state.get(CURRENT_RESEARCH_KEY)
if not research_id:
    with header:
        page_header("Research", "Research results")
    st.info("No research selected yet. Start a new research or open one from History.", icon=":material/info:")
    left, right = st.columns(2)
    left.page_link("ui/pages/research.py", label="Start a new research", icon=":material/travel_explore:")
    right.page_link("ui/pages/history.py", label="Open research history", icon=":material/history:")
    st.stop()

# Prefer the stored copy; fall back to the in-memory snapshot if persistence failed.
snapshot = ReportService().get_snapshot(research_id)
if snapshot is None:
    last = st.session_state.get(LAST_SNAPSHOT_KEY)
    if last is not None and last.research_id == research_id:
        snapshot = last
        st.warning("This session is not in the database (it could not be saved); showing the in-memory copy.")
language = snapshot.language.value if snapshot else "en"
with header:
    page_header(t("Research", language), t("Research results", language))
if snapshot is None:
    st.error(f"Research session `{research_id}` was not found. It may have been deleted.")
    st.stop()

render_snapshot(snapshot)

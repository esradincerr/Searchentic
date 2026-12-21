"""'Continue research' button, shared by the results view and the history page."""

from __future__ import annotations

import streamlit as st

from config import get_settings
from models.research import ResearchConfig
from models.session import ResearchSnapshot
from services.report_service import ReportService
from services.research_job import ResearchJob
from services.research_service import ResearchService, build_research_components
from tools.localization import t
from ui.state import RESEARCH_JOB_KEY, credential_status, get_preferences


def _start(snapshot: ResearchSnapshot) -> str | None:
    """Continue ``snapshot`` in the background; return a problem text if that is impossible."""
    settings, prefs = get_settings(), get_preferences()
    stored = ResearchConfig.model_validate(snapshot.config)

    # Step 1: use the model chosen in Settings (the old one may have run out of quota), but
    # never mix invented demo data into a real research, or the other way round
    provider, model = prefs.llm_provider, prefs.llm_model
    if "mock" in (stored.llm_provider, provider) and stored.llm_provider != provider:
        provider, model = stored.llm_provider, stored.llm_model
    creds = credential_status(settings)
    if not creds.get(provider, False):
        return f"No API key configured for `{provider}`. Add it to `.env` or choose another provider in Settings."
    if not snapshot.is_demo and not creds["tavily"]:
        return "`TAVILY_API_KEY` is missing in `.env`."

    # Step 2: same session ID and limits, so the stored session is completed, not copied
    components = build_research_components(
        settings, provider=provider, model=model, use_mock_search=snapshot.is_demo,
        include_openalex=stored.include_openalex,
    )
    config = stored.model_copy(
        update={"llm_provider": components.provider_name, "llm_model": components.model_name}
    )
    job = ResearchJob(ResearchService(components, settings=settings), config, resume_from=snapshot)
    st.session_state[RESEARCH_JOB_KEY] = job.start()
    return None


def resume_button(research_id: str, *, key: str, language: str = "en") -> None:
    """Draw the button; a click continues the stored session and opens the live view."""
    running = st.session_state.get(RESEARCH_JOB_KEY)
    busy = (running is not None and not running.done) or ResearchJob.is_active(research_id)
    if not st.button(
        t("Continue research", language),
        key=key,
        icon=":material/resume:",
        disabled=busy,
        help=t("Continues with the first unfinished agent; finished agents do not run again.", language),
    ):
        return
    snapshot = ReportService().get_snapshot(research_id)
    if snapshot is None or not snapshot.can_resume:
        st.warning(t("This research can no longer be continued.", language))
        return
    problem = _start(snapshot)
    if problem:
        st.warning(problem, icon=":material/key_off:")
        return
    st.switch_page("ui/pages/research.py")

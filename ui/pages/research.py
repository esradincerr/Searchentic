"""New research page: configure a question, run the six-agent workflow, watch live progress."""

from __future__ import annotations

import streamlit as st

from config import get_settings
from services.research_job import ResearchJob
from services.research_service import ResearchService, build_research_components, build_research_config
from tools.localization import t
from ui.components.agent_panel import AgentActivityPanel
from ui.components.results import render_snapshot
from ui.state import LAST_SNAPSHOT_KEY, RESEARCH_JOB_KEY, credential_status, get_preferences, open_research

settings = get_settings()
prefs = get_preferences()
creds = credential_status(settings)

st.html(
    '<div class="rai-hero">'
    '<div class="rai-eyebrow">Multi-agent research assistant</div>'
    '<p class="rai-title">Ask a question. Six AI agents research it as a team.</p>'
    '<p class="rai-subtitle">A single chatbot can invent sources and nobody checks its answer. Here each agent '
    "has one job, the agents check each other, and every citation is verified by code.</p>"
    '<div class="rai-steps">'
    '<div class="rai-step"><div class="st-num">1</div><div class="st-title">You ask</div>'
    '<div class="st-why">Any research question, in English or Turkish.</div></div>'
    '<div class="rai-step-arrow">→</div>'
    '<div class="rai-step"><div class="st-num">2</div><div class="st-title">Six agents work as a team</div>'
    '<div class="st-why">Plan, search the web and arXiv in parallel, analyze, and a Critic checks the quality.</div></div>'
    '<div class="rai-step-arrow">→</div>'
    '<div class="rai-step"><div class="st-num">3</div><div class="st-title">You get a verified report</div>'
    '<div class="st-why">Every [n] citation links to a real, retrieved source.</div></div>'
    "</div></div>"
)

with st.expander("How do the agents collaborate?", icon=":material/hub:", expanded=False):
    st.html(
        '<div class="rai-flow">'
        '<div class="rai-node"><div class="n-step">STEP 1</div><div class="n-title">Planner</div>'
        '<div class="n-desc">Splits the question into subtopics and search queries</div></div>'
        '<div class="rai-arrow">→</div>'
        '<div class="rai-stack"><div class="rai-parallel">IN PARALLEL</div>'
        '<div class="rai-node"><div class="n-step">STEP 2a</div><div class="n-title">Web Research</div>'
        '<div class="n-desc">Tavily search, evidence extraction</div></div>'
        '<div class="rai-node"><div class="n-step">STEP 2b</div><div class="n-title">Academic Research</div>'
        '<div class="n-desc">arXiv papers (abstract level)</div></div></div>'
        '<div class="rai-arrow">→</div>'
        '<div class="rai-node"><div class="n-step">STEP 3</div><div class="n-title">Analysis</div>'
        '<div class="n-desc">Common findings, contradictions, source-linked claims</div></div>'
        '<div class="rai-arrow">→</div>'
        '<div class="rai-node"><div class="n-step">STEP 4</div><div class="n-title">Critic</div>'
        '<div class="n-desc">Scores coverage and evidence</div>'
        '<div class="rai-loop">↺ not enough? new queries → step 2</div></div>'
        '<div class="rai-arrow">→</div>'
        '<div class="rai-node"><div class="n-step">STEP 5</div><div class="n-title">Writer</div>'
        '<div class="n-desc">Report with [n] citations, checked by code</div></div>'
        "</div>"
    )
    st.caption(
        "All agents share one typed research state managed by LangGraph. Off-topic sources are filtered "
        "before analysis, and the Critic can send the team back to search, up to a fixed limit."
    )

EXAMPLES = [
    "What are the main barriers to commercializing solid-state batteries?",
    "How effective are large language models at detecting phishing emails?",
    "Yapay zeka destekli tıbbi görüntü analizinin klinik doğruluğu nedir?",
]


def _use_example() -> None:
    """Copy the chosen example into the question box (the menu closes by itself)."""
    st.session_state["research_query"] = st.session_state["research_example"]


# Step 0: collect the result of a background run that has ended
job: ResearchJob | None = st.session_state.get(RESEARCH_JOB_KEY)
if job is not None and job.done:
    del st.session_state[RESEARCH_JOB_KEY]
    run_language = job.config.language.value
    if job.snapshot is None:
        st.error(f"The research ended unexpectedly: {job.error}", icon=":material/error:")
    else:
        st.session_state[LAST_SNAPSHOT_KEY] = job.snapshot
        open_research(job.snapshot.research_id)
        if job.snapshot.stopped_by_user:
            st.toast(t("Research stopped.", run_language), icon=":material/stop_circle:")
        elif job.snapshot.status.value == "completed":
            st.toast(t("Research finished.", run_language), icon=":material/task_alt:")
        else:
            st.toast(t("Research failed - see the error below.", run_language), icon=":material/error:")
    job = None

# Step 1: research question and main options
with st.container(border=True, key="ask_card"):
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        st.html(
            '<div class="ask-head"><div class="ask-title">What do you want to find out?</div>'
            '<div class="ask-sub">Write one clear question. The agents do the rest.</div></div>'
        )
        st.menu_button(
            "Example questions", EXAMPLES, key="research_example", on_click=_use_example, icon=":material/lightbulb:",
        )
    query = st.text_area(
        "Research question",
        key="research_query",
        height=120,
        max_chars=2000,
        placeholder=f"e.g. {EXAMPLES[0]}",
        label_visibility="collapsed",
    )

    c1, c2, c3 = st.columns([2, 1.3, 1.4])
    depth = c1.segmented_control(
        "Research depth",
        ["quick", "standard", "deep"],
        default=prefs.default_depth,
        format_func=str.title,
        key="research_depth",
        help="Quick: 3 subtopics / ~5 sources / 1 refinement. Standard: 5 / ~12 / 2. Deep: 8 / ~25 / 3.",
    )
    language = c2.segmented_control(
        "Report language",
        ["en", "tr"],
        default=prefs.default_language,
        format_func=lambda v: "English" if v == "en" else "Türkçe",
        key="research_language",
    )
    depth_hint = {
        "quick": "Fastest: 3 subtopics, about 5 sources, 1 Critic refinement. Best for a live demo.",
        "standard": "Balanced: 5 subtopics, about 12 sources, up to 2 Critic refinements.",
        "deep": "Most thorough: 8 subtopics, about 25 sources, up to 3 Critic refinements. Slowest.",
    }
    c1.caption(depth_hint.get(depth or prefs.default_depth, ""))
    c2.caption("The report and every result tab (Findings, Sources, Quality, Agents, Export) use this language.")
    with c3:
        include_academic = st.toggle(
            "Academic search (arXiv)", value=prefs.include_academic, key="research_academic",
            help="Adds scientific papers next to web pages, so claims can rest on research, not only news.",
        )
        offline_search = st.toggle(
            "Offline demo search",
            value=prefs.offline_search or prefs.llm_provider == "mock",
            disabled=prefs.llm_provider == "mock",
            key="research_offline",
            help="Runs the whole research offline, like the mock provider in Settings: sample sources and sample "
                 "AI answers, no API calls. Results are not real research.",
        )

    # Step 2: optional per-run overrides of the research mode profile
    profile = settings.get_mode_profile(depth or prefs.default_depth, max_retries_override=prefs.max_retries_override)
    with st.expander("Advanced configuration", icon=":material/tune:"):
        a1, a2, a3, a4, a5 = st.columns(5)
        max_subtopics = a1.number_input("Max subtopics", 1, 20, profile.max_initial_subtopics)
        max_web = a2.number_input("Max web queries", 1, 20, profile.max_initial_web_queries)
        max_academic = a3.number_input("Max academic queries", 0, 15, profile.max_initial_academic_queries)
        target_sources = a4.number_input("Target sources", 1, 100, profile.target_total_sources)
        max_retries = a5.number_input("Max refinements", 0, 10, profile.max_refinement_attempts)
        st.caption(
            f"Budget guardrails: at most {profile.max_api_calls} API calls and {profile.max_tokens:,} tokens "
            "per run (set in .env). The target number of sources is not guaranteed."
        )

    # Step 3: check credentials before allowing a live run
    problems: list[str] = []
    # Demo mode is all or nothing: the switch also replaces the LLM, so it never uses API quota
    demo_mode = offline_search or prefs.llm_provider == "mock"
    if not demo_mode and not creds.get(prefs.llm_provider, False):
        problems.append(f"No API key configured for `{prefs.llm_provider}`. Add it to `.env` or choose another provider in Settings.")
    if not demo_mode and not creds["tavily"]:
        problems.append("`TAVILY_API_KEY` is missing: enable *Offline demo search* or add the key to `.env`.")

    clean_query = (query or "").strip()
    start = st.button(
        "Research is running..." if job else "Start research",
        type="primary",
        icon=":material/hourglass_top:" if job else ":material/play_arrow:",
        key="start_research",
        width="stretch",
        disabled=len(clean_query) < 3 or bool(problems) or job is not None,
    )

for problem in problems:
    st.warning(problem, icon=":material/key_off:")
if demo_mode:
    how = ("Configure a real provider in Settings" if prefs.llm_provider == "mock"
           else "Switch off *Offline demo search*")
    st.info("Demo mode: the mock LLM and mock search produce synthetic results (no API calls). "
            f"{how} for actual research.", icon=":material/science:")

# Step 4: start the workflow in the background, so the page stays usable and can stop it
if start:
    components = build_research_components(
        settings,
        provider="mock" if demo_mode else prefs.llm_provider,
        model=None if demo_mode else prefs.llm_model,
        use_mock_search=demo_mode,
        include_openalex=prefs.include_openalex,
    )
    config = build_research_config(
        settings,
        query=clean_query,
        depth=depth or prefs.default_depth,
        language=language or prefs.default_language,
        include_academic=include_academic,
        include_openalex=prefs.include_openalex,
        llm_provider=components.provider_name,
        llm_model=components.model_name,
        max_retries=int(max_retries),
    ).model_copy(
        update={
            "max_subtopics": int(max_subtopics),
            "max_web_queries": int(max_web),
            "max_academic_queries": int(max_academic),
            "target_total_sources": int(target_sources),
        }
    )

    service = ResearchService(components, settings=settings)
    st.session_state[RESEARCH_JOB_KEY] = ResearchJob(service, config).start()
    st.rerun()


@st.fragment(run_every=1.0)
def live_activity(running: ResearchJob) -> None:
    """Agent cards and the stop button, redrawn every second from the real workflow events."""
    if running.done:
        st.rerun()
    lang = running.config.language.value
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        st.markdown(f"### {t('Agent activity', lang)}")
        st.button(
            t("Stop research", lang),
            key="stop_research",
            icon=":material/stop_circle:",
            help=t("Stops now; sources found so far are kept, but no report is written.", lang),
            on_click=running.stop,
        )
    st.caption(f":material/progress_activity: {t('Agents are working...', lang)} {running.elapsed:.0f}s · {running.config.query}")
    AgentActivityPanel(
        include_academic=running.config.include_academic, language=lang, events=list(running.events),
        earlier=running.resume_from.agent_executions if running.resume_from else None,
    )


# Step 5: live progress of the running research, otherwise the most recent result of this browser session
last = st.session_state.get(LAST_SNAPSHOT_KEY)
if job is not None:
    live_activity(job)
elif last is not None:
    st.divider()
    render_snapshot(last)

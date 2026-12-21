"""Analytics: metrics computed only from stored research sessions (nothing is simulated)."""

from __future__ import annotations

import streamlit as st

from services.metrics_service import MetricsService
from services.report_service import ReportService
from ui.components import charts
from ui.components.layout import page_header

page_header("Library", "Analytics", "All figures are computed from the research sessions stored in the local database.")

summary = MetricsService().get_analytics()
if summary.total_sessions == 0:
    st.info("No research sessions yet. Analytics appear after the first run.", icon=":material/monitoring:")
    st.page_link("ui/pages/research.py", label="Start a new research", icon=":material/travel_explore:")
    st.stop()

# Step 1: headline numbers
c = st.columns(5)
c[0].metric("Research sessions", summary.total_sessions,
            help=f"{summary.completed_sessions} completed, {summary.failed_sessions} failed, {summary.running_sessions} running/interrupted")
c[1].metric("Avg. execution time", f"{summary.avg_duration_sec:.1f}s" if summary.avg_duration_sec is not None else "n/a",
            help="Completed sessions only.")
c[2].metric("Sources collected", summary.total_web_sources + summary.total_academic_sources,
            help=f"{summary.total_web_sources} web, {summary.total_academic_sources} academic")
c[3].metric("Avg. refinements", f"{summary.avg_refinements_per_session:.2f}" if summary.avg_refinements_per_session is not None else "n/a")
c[4].metric("Avg. Critic score", f"{summary.avg_final_quality_score:.0f}/100" if summary.avg_final_quality_score is not None else "n/a",
            help="Heuristic: mean of each session's final Critic assessment.")

c = st.columns(3)
c[0].metric("Total tokens", f"{summary.total_tokens:,}" if summary.total_tokens is not None else "not reported",
            help=f"{summary.sessions_with_token_data} session(s) reported token usage.")
c[1].metric("Avg. tokens / session", f"{summary.avg_tokens_per_session:,.0f}" if summary.avg_tokens_per_session is not None else "n/a")
c[2].metric("Estimated API cost",
            f"${summary.total_estimated_cost_usd:.4f}" if summary.total_estimated_cost_usd is not None else "not configured",
            help="Shown only when LLM_INPUT_COST_PER_MILLION_TOKENS and LLM_OUTPUT_COST_PER_MILLION_TOKENS are set in .env.")

# Step 2: charts
left, right = st.columns(2)
with left:
    st.markdown("#### Web vs academic sources (recent sessions)")
    recent = list(reversed(ReportService().list_history(limit=12)))
    st.plotly_chart(
        charts.source_mix_bar(
            [f"{s.created_at.astimezone():%m-%d %H:%M}" for s in recent],
            [s.web_source_count for s in recent],
            [s.academic_source_count for s in recent],
        ),
        key="source_mix",
    )
with right:
    st.markdown("#### Average agent execution time")
    if summary.agent_durations:
        st.plotly_chart(
            charts.horizontal_bar(
                [charts.AGENT_LABELS.get(a.agent_name, a.agent_name) for a in summary.agent_durations],
                [a.avg_duration_sec for a in summary.agent_durations],
                unit="s",
                x_title="Seconds per execution",
            ),
            key="agent_durations",
        )

left, right = st.columns(2)
with left:
    st.markdown("#### Refinement iterations per session")
    dist = dict(sorted(summary.refinement_distribution.items()))
    st.plotly_chart(
        charts.vertical_bar([str(k) for k in dist], list(dist.values()), y_title="Sessions",
                            x_title="Refinements", hover_unit="session(s)"),
        key="refinements",
    )
with right:
    st.markdown("#### Agent executions")
    st.dataframe(
        [
            {
                "agent": charts.AGENT_LABELS.get(a.agent_name, a.agent_name),
                "executions": a.executions,
                "failures": a.failures,
                "avg (s)": a.avg_duration_sec,
                "total (s)": a.total_duration_sec,
            }
            for a in summary.agent_durations
        ],
        hide_index=True,
    )

st.caption(
    f"Depth: {summary.depth_distribution} · Language: {summary.language_distribution} · "
    f"Provider: {summary.provider_distribution}"
)

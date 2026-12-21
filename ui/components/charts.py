"""Plotly chart builders for the dashboard.

Conventions (shared data-viz method): categorical hues in a fixed order, thin bars
with 4px rounded ends, 2px lines with 8px markers, recessive grid, one y-axis per
chart, hover tooltips on every mark, legends only when there are 2+ series.
"""

from __future__ import annotations

from collections.abc import Sequence

import plotly.graph_objects as go

from models.research import AgentExecutionRecord
from tools.localization import t

# Categorical slots 1-3 of the reference palette (validated for adjacent and all-pairs use)
SERIES_1 = "#2a78d6"  # blue  - web sources / primary single series
SERIES_2 = "#eb6834"  # orange - academic sources
SERIES_3 = "#1baf7a"  # aqua
STATUS_CRITICAL = "#e34948"
GRID = "rgba(128,128,128,0.18)"

AGENT_LABELS = {
    "planner_agent": "Planner",
    "web_research_agent": "Web Research",
    "academic_research_agent": "Academic Research",
    "analysis_agent": "Analysis",
    "critic_agent": "Critic",
    "writer_agent": "Writer",
    "single_agent": "Single Agent",
}


def _layout(fig: go.Figure, *, height: int = 300, x_title: str = "", y_title: str = "", legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=8, b=8),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal"),
        bargap=0.35,
        hoverlabel=dict(namelength=-1),
    )
    fig.update_xaxes(title_text=x_title, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title_text=y_title, gridcolor=GRID, zeroline=False)
    return fig


def horizontal_bar(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    unit: str,
    x_title: str,
    color: str = SERIES_1,
    x_range: tuple[float, float] | None = None,
) -> go.Figure:
    """Single-series horizontal bar chart (magnitude per category); long labels are shortened."""
    short = [label if len(label) <= 46 else label[:44].rstrip() + "…" for label in labels]
    fig = go.Figure(
        go.Bar(
            x=list(values),
            y=short,
            customdata=list(labels),
            orientation="h",
            marker=dict(color=color, cornerradius=4),
            hovertemplate=f"%{{customdata}}: %{{x:.3f}} {unit}<extra></extra>",
            text=[f"{v:.3g}" for v in values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_yaxes(autorange="reversed")
    if x_range is not None:
        fig.update_xaxes(range=list(x_range))
    return _layout(fig, height=max(180, 46 * len(labels) + 40), x_title=x_title)


def vertical_bar(labels: Sequence[str], values: Sequence[float], *, y_title: str, x_title: str = "", hover_unit: str = "") -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=list(labels),
            y=list(values),
            marker=dict(color=SERIES_1, cornerradius=4),
            hovertemplate=f"%{{x}}: %{{y}} {hover_unit}<extra></extra>",
        )
    )
    return _layout(fig, x_title=x_title, y_title=y_title)


def source_mix_bar(session_labels: Sequence[str], web: Sequence[int], academic: Sequence[int]) -> go.Figure:
    """Stacked bars: web vs academic sources per session (2 series, legend + hover)."""
    fig = go.Figure()
    for name, values, color in (("Web", web, SERIES_1), ("Academic", academic, SERIES_2)):
        fig.add_trace(
            go.Bar(
                name=name,
                x=list(session_labels),
                y=list(values),
                marker=dict(color=color, line=dict(width=2, color="rgba(0,0,0,0)")),
                hovertemplate=f"%{{x}}<br>{name}: %{{y}}<extra></extra>",
            )
        )
    fig.update_layout(barmode="stack")
    return _layout(fig, y_title="Sources", legend=True)


def quality_by_iteration(iterations: Sequence[int], overall: Sequence[float], language: str = "en") -> go.Figure:
    """Single-series line: heuristic overall quality per Critic iteration."""
    fig = go.Figure(
        go.Scatter(
            x=list(iterations),
            y=list(overall),
            mode="lines+markers+text",
            line=dict(color=SERIES_1, width=2),
            marker=dict(size=9, color=SERIES_1),
            text=[f"{v:.0f}" for v in overall],
            textposition="top center",
            hovertemplate=f"{t('Iteration', language)} %{{x}}: %{{y:.0f}}/100 ({t('heuristic', language)})<extra></extra>",
        )
    )
    fig.update_xaxes(dtick=1)
    fig.update_yaxes(range=[0, 105])
    return _layout(fig, height=260, x_title=t("Critic iteration", language),
                   y_title=t("Overall score (heuristic)", language))


def execution_timeline(executions: Sequence[AgentExecutionRecord], language: str = "en") -> go.Figure:
    """Gantt-style timeline from real start/finish timestamps (seconds since start)."""
    records = [r for r in executions if r.completed_at is not None]
    if not records:
        return _layout(go.Figure(), height=120)
    records.sort(key=lambda r: r.started_at)
    origin = records[0].started_at
    busy_until, idle = origin, 0.0
    fig = go.Figure()
    for rec in records:
        # Cut out the pause of a research that was stopped and continued later
        gap = (rec.started_at - busy_until).total_seconds()
        if gap > 5:
            idle += gap
        busy_until = max(busy_until, rec.completed_at)
        start = (rec.started_at - origin).total_seconds() - idle
        duration = max((rec.completed_at - rec.started_at).total_seconds(), 0.001)
        label = t(AGENT_LABELS.get(rec.agent_name.value, rec.agent_name.value), language)
        failed = rec.status.value == "failed"
        fig.add_trace(
            go.Bar(
                x=[duration],
                base=[start],
                y=[label],
                orientation="h",
                marker=dict(color=STATUS_CRITICAL if failed else SERIES_1, cornerradius=4),
                hovertemplate=(
                    f"{label} ({t('iteration', language)} {rec.iteration})<br>{t('start', language)} +%{{base:.2f}}s<br>"
                    f"{t('duration', language)} %{{x:.2f}}s<br>{t('status', language)}: {t(rec.status.value, language)}<extra></extra>"
                ),
                showlegend=False,
            )
        )
    used = {r.agent_name.value for r in records}
    order = [t(label, language) for key, label in AGENT_LABELS.items() if key in used]
    fig.update_yaxes(categoryorder="array", categoryarray=order, autorange="reversed")
    fig.update_layout(barmode="overlay")
    return _layout(fig, height=max(200, 44 * len(order) + 60), x_title=t("Seconds since research start", language))

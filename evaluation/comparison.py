"""Compare System A (single agent) and System B (multi-agent) on benchmark results.

Statistics are deliberately simple and exact for small samples:
  * per-architecture mean and standard deviation (undefined values are skipped and counted)
  * paired per-question comparison: wins / ties / losses for System B, respecting
    whether higher or lower is better for each metric
  * a two-sided exact sign test on the non-tied pairs

No outcome is assumed: the tables simply report whatever the runs produced.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pydantic import BaseModel, Field

from models.evaluation import (
    HIGHER_IS_BETTER,
    METRIC_PROVENANCE,
    ArchitectureType,
    BenchmarkComparisonRecord,
    MetricProvenance,
)

QUALITY_METRICS = ["topic_coverage", "citation_validity", "evidence_support", "source_diversity", "unsupported_claim_rate"]
EFFICIENCY_METRICS = ["execution_time_seconds", "api_calls", "total_tokens", "estimated_cost_usd"]
METRIC_LABELS = {
    "topic_coverage": "Topic coverage",
    "citation_validity": "Citation validity",
    "evidence_support": "Evidence support",
    "source_diversity": "Source diversity",
    "unsupported_claim_rate": "Unsupported claim rate",
    "execution_time_seconds": "Execution time (s)",
    "api_calls": "API calls",
    "total_tokens": "Tokens",
    "estimated_cost_usd": "Est. cost (USD)",
}
ARCH_LABELS = {ArchitectureType.SINGLE_AGENT: "System A: single agent", ArchitectureType.MULTI_AGENT: "System B: multi-agent"}
# Fixed colors per architecture (reference palette slots 1 and 2)
ARCH_COLORS = {ArchitectureType.SINGLE_AGENT: "#2a78d6", ArchitectureType.MULTI_AGENT: "#eb6834"}
HUMAN_SCORES = ["factual_grounding_score", "completeness_score", "clarity_score", "citation_accuracy_score"]
JUDGE_SCORES = ["factual_grounding_score", "completeness_score", "clarity_score"]


class MetricSummary(BaseModel):
    metric: str
    architecture: ArchitectureType
    provenance: MetricProvenance
    n: int
    n_undefined: int
    mean: float | None
    std: float | None


class PairedComparison(BaseModel):
    metric: str
    higher_is_better: bool
    n_pairs: int
    mean_single: float | None
    mean_multi: float | None
    mean_difference: float | None = Field(description="multi-agent minus single-agent, over complete pairs")
    multi_better: int
    ties: int
    multi_worse: int
    sign_test_p: float | None


class ScoreSummary(BaseModel):
    source: str  # "human" or "llm_judge"
    architecture: ArchitectureType
    score: str
    n: int
    mean: float | None


class ComparisonSummary(BaseModel):
    benchmark_run_id: str
    is_demo: bool
    provider: str
    model_name: str
    n_questions: int
    failed_runs: dict[str, int]
    metric_summaries: list[MetricSummary]
    paired: list[PairedComparison]
    human_scores: list[ScoreSummary]
    judge_scores: list[ScoreSummary]


def sign_test_p_value(wins: int, losses: int) -> float:
    """Two-sided exact binomial sign test (ties already removed)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def _value(record: BenchmarkComparisonRecord, metric: str) -> float | None:
    value = getattr(record.metrics, metric)
    return None if value is None else float(value)


def compare(records: list[BenchmarkComparisonRecord]) -> ComparisonSummary:
    if not records:
        raise ValueError("No benchmark records to compare.")
    by_arch: dict[ArchitectureType, list[BenchmarkComparisonRecord]] = defaultdict(list)
    for record in records:
        by_arch[record.architecture].append(record)

    summaries: list[MetricSummary] = []
    for metric in QUALITY_METRICS + EFFICIENCY_METRICS:
        for arch, rows in by_arch.items():
            values = [v for v in (_value(r, metric) for r in rows) if v is not None]
            summaries.append(
                MetricSummary(
                    metric=metric,
                    architecture=arch,
                    provenance=METRIC_PROVENANCE[metric],
                    n=len(values),
                    n_undefined=len(rows) - len(values),
                    mean=statistics.fmean(values) if values else None,
                    std=statistics.stdev(values) if len(values) > 1 else None,
                )
            )

    pairs: dict[str, dict[ArchitectureType, BenchmarkComparisonRecord]] = defaultdict(dict)
    for record in records:
        pairs[record.question_id][record.architecture] = record
    paired: list[PairedComparison] = []
    for metric in QUALITY_METRICS + EFFICIENCY_METRICS:
        higher = HIGHER_IS_BETTER[metric]
        singles, multis, better, worse, ties = [], [], 0, 0, 0
        for pair in pairs.values():
            a = pair.get(ArchitectureType.SINGLE_AGENT)
            b = pair.get(ArchitectureType.MULTI_AGENT)
            va = _value(a, metric) if a else None
            vb = _value(b, metric) if b else None
            if va is None or vb is None:
                continue
            singles.append(va)
            multis.append(vb)
            if math.isclose(va, vb, rel_tol=1e-9, abs_tol=1e-9):
                ties += 1
            elif (vb > va) == higher:
                better += 1
            else:
                worse += 1
        n = len(singles)
        paired.append(
            PairedComparison(
                metric=metric,
                higher_is_better=higher,
                n_pairs=n,
                mean_single=statistics.fmean(singles) if n else None,
                mean_multi=statistics.fmean(multis) if n else None,
                mean_difference=statistics.fmean(b - a for a, b in zip(singles, multis, strict=True)) if n else None,
                multi_better=better,
                ties=ties,
                multi_worse=worse,
                sign_test_p=sign_test_p_value(better, worse) if n else None,
            )
        )

    def _scores(source: str, names: list[str]) -> list[ScoreSummary]:
        out: list[ScoreSummary] = []
        for arch, rows in by_arch.items():
            reviews = [r.human_review if source == "human" else r.llm_judge for r in rows]
            reviews = [rv for rv in reviews if rv is not None]
            for name in names:
                vals = [float(getattr(rv, name)) for rv in reviews]
                out.append(ScoreSummary(source=source, architecture=arch, score=name, n=len(vals),
                                        mean=statistics.fmean(vals) if vals else None))
        return out

    first = records[0]
    return ComparisonSummary(
        benchmark_run_id=first.benchmark_run_id,
        is_demo=any(r.is_demo for r in records),
        provider=first.provider,
        model_name=first.model_name,
        n_questions=len(pairs),
        failed_runs={arch.value: sum(r.status != "completed" for r in rows) for arch, rows in by_arch.items()},
        metric_summaries=summaries,
        paired=paired,
        human_scores=_scores("human", HUMAN_SCORES),
        judge_scores=_scores("llm_judge", JUDGE_SCORES),
    )


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def to_markdown(summary: ComparisonSummary, records: list[BenchmarkComparisonRecord]) -> str:
    lines = [f"# Benchmark comparison `{summary.benchmark_run_id}`", ""]
    if summary.is_demo:
        lines += [
            "> **DEMO RUN - pipeline verification only.** These results were produced with mock",
            "> providers and synthetic sources. They say nothing about the real single-agent vs",
            "> multi-agent comparison and must not be reported as findings.",
            "",
        ]
    lines += [
        f"- LLM: `{summary.provider}/{summary.model_name}` (same model for both systems)",
        f"- Questions: {summary.n_questions} · failed runs: {summary.failed_runs}",
        "- Provenance: `deterministic` = exact computation; `automatic_lexical` = TF-IDF word overlap "
        "heuristic (not truth); LLM-judge and human scores are reported separately below.",
        "",
        "## Paired comparison (System B vs System A, same question)",
        "",
        "| Metric | Provenance | Better is | A mean | B mean | B − A | B better / tie / worse | sign test p |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p in summary.paired:
        lines.append(
            f"| {METRIC_LABELS[p.metric]} | {METRIC_PROVENANCE[p.metric].value} | "
            f"{'higher' if p.higher_is_better else 'lower'} | {_fmt(p.mean_single)} | {_fmt(p.mean_multi)} | "
            f"{_fmt(p.mean_difference)} | {p.multi_better} / {p.ties} / {p.multi_worse} (n={p.n_pairs}) | "
            f"{_fmt(p.sign_test_p)} |"
        )
    lines += [
        "",
        "A small p-value (e.g. < 0.05) suggests a consistent difference; with few questions the test has "
        "low power, so a large p-value is *not* evidence that the systems are equal.",
        "",
        "## Per-architecture summary",
        "",
        "| Metric | System | n | undefined | mean | std |",
        "|---|---|---|---|---|---|",
    ]
    for m in summary.metric_summaries:
        lines.append(
            f"| {METRIC_LABELS[m.metric]} | {ARCH_LABELS[m.architecture]} | {m.n} | {m.n_undefined} | "
            f"{_fmt(m.mean)} | {_fmt(m.std)} |"
        )
    for title, scores in (("Human review (1-5)", summary.human_scores), ("LLM-as-a-judge (1-5, same model family; biased)", summary.judge_scores)):
        rated = [s for s in scores if s.n]
        lines += ["", f"## {title}", ""]
        if not rated:
            lines.append("No scores recorded.")
            continue
        lines += ["| Score | System | n | mean |", "|---|---|---|---|"]
        lines += [f"| {s.score} | {ARCH_LABELS[s.architecture]} | {s.n} | {_fmt(s.mean, 2)} |" for s in rated]
    lines += ["", "## Per-question results", "",
              "| Question | Domain | System | Status | Coverage | Citation validity | Evidence support | Unsupported | Diversity | Time (s) | API calls |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(records, key=lambda x: (x.question_id, x.architecture.value)):
        m = r.metrics
        lines.append(
            f"| {r.question_id} | {r.domain} | {ARCH_LABELS[r.architecture]} | {r.status} | {_fmt(m.topic_coverage, 2)} | "
            f"{_fmt(m.citation_validity, 2)} | {_fmt(m.evidence_support, 2)} | {_fmt(m.unsupported_claim_rate, 2)} | "
            f"{_fmt(m.source_diversity, 2)} | {m.execution_time_seconds:.1f} | {m.api_calls} |"
        )
    return "\n".join(lines) + "\n"


def _layout(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=36, b=8), bargap=0.3, bargroupgap=0.06,
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0, traceorder="normal"),
    )
    fig.update_xaxes(gridcolor="rgba(128,128,128,0.18)")
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)", zeroline=False)
    return fig


def quality_chart(summary: ComparisonSummary) -> go.Figure:
    """Grouped bars: mean of each quality metric per architecture (error bars = std)."""
    fig = go.Figure()
    for arch in (ArchitectureType.SINGLE_AGENT, ArchitectureType.MULTI_AGENT):
        rows = {m.metric: m for m in summary.metric_summaries if m.architecture == arch}
        if not rows:
            continue
        fig.add_trace(
            go.Bar(
                name=ARCH_LABELS[arch],
                x=[METRIC_LABELS[k] for k in QUALITY_METRICS],
                y=[rows[k].mean if rows.get(k) else None for k in QUALITY_METRICS],
                error_y=dict(type="data", array=[(rows[k].std or 0) if rows.get(k) else 0 for k in QUALITY_METRICS], thickness=1.2),
                marker=dict(color=ARCH_COLORS[arch], cornerradius=4),
                hovertemplate="%{x}<br>" + ARCH_LABELS[arch] + ": %{y:.3f}<extra></extra>",
            )
        )
    fig.update_yaxes(range=[0, 1.05], title_text="Mean (0-1)")
    fig.update_layout(barmode="group")
    return _layout(fig)


def efficiency_chart(summary: ComparisonSummary) -> go.Figure:
    """Three small panels (own y-axis each): execution time, API calls, tokens."""
    metrics = ["execution_time_seconds", "api_calls", "total_tokens"]
    fig = make_subplots(rows=1, cols=3, subplot_titles=[METRIC_LABELS[m] for m in metrics])
    for col, metric in enumerate(metrics, start=1):
        for arch in (ArchitectureType.SINGLE_AGENT, ArchitectureType.MULTI_AGENT):
            row = next((m for m in summary.metric_summaries if m.metric == metric and m.architecture == arch), None)
            if row is None:
                continue
            fig.add_trace(
                go.Bar(
                    name=ARCH_LABELS[arch], x=[ARCH_LABELS[arch].split(":")[0]], y=[row.mean],
                    marker=dict(color=ARCH_COLORS[arch], cornerradius=4), showlegend=col == 1,
                    hovertemplate=ARCH_LABELS[arch] + ": %{y:.2f}<extra></extra>",
                ),
                row=1, col=col,
            )
    return _layout(fig, height=320)


def per_question_chart(records: list[BenchmarkComparisonRecord], metric: str) -> go.Figure:
    """Dumbbell chart: the two systems' values for each question, connected by a line."""
    by_q: dict[str, dict[ArchitectureType, float | None]] = defaultdict(dict)
    for r in records:
        by_q[r.question_id][r.architecture] = _value(r, metric)
    questions = sorted(by_q)
    fig = go.Figure()
    for q in questions:
        vals = [v for v in by_q[q].values() if v is not None]
        if len(vals) == 2:
            fig.add_trace(go.Scatter(x=vals, y=[q, q], mode="lines", line=dict(color="rgba(128,128,128,0.45)", width=2),
                                     showlegend=False, hoverinfo="skip"))
    for arch in (ArchitectureType.SINGLE_AGENT, ArchitectureType.MULTI_AGENT):
        xs = [by_q[q].get(arch) for q in questions]
        fig.add_trace(go.Scatter(
            x=xs, y=questions, mode="markers", name=ARCH_LABELS[arch],
            marker=dict(size=10, color=ARCH_COLORS[arch], line=dict(width=2, color="rgba(255,255,255,0.9)")),
            hovertemplate="%{y}<br>" + ARCH_LABELS[arch] + f" {METRIC_LABELS[metric]}: %{{x:.3f}}<extra></extra>",
        ))
    fig.update_yaxes(autorange="reversed", title_text="Question")
    fig.update_xaxes(title_text=METRIC_LABELS[metric])
    return _layout(fig, height=max(260, 30 * len(questions) + 90))


def write_html(summary: ComparisonSummary, records: list[BenchmarkComparisonRecord], path: Path) -> Path:
    """Single HTML page with the comparison charts (Plotly JS loaded from its CDN)."""
    parts = [
        quality_chart(summary).to_html(full_html=False, include_plotlyjs="cdn"),
        efficiency_chart(summary).to_html(full_html=False, include_plotlyjs=False),
        per_question_chart(records, "topic_coverage").to_html(full_html=False, include_plotlyjs=False),
    ]
    banner = (
        "<p style='background:#fdebd3;color:#8a2c0d;padding:8px;font-weight:600'>DEMO RUN - mock providers, "
        "pipeline verification only. Not research results.</p>" if summary.is_demo else ""
    )
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><title>Searchentic benchmark "
        f"{summary.benchmark_run_id}</title></head><body style='font-family:sans-serif;max-width:1100px;margin:auto'>"
        f"<h1>Benchmark {summary.benchmark_run_id}</h1>{banner}"
        f"<p>LLM: {summary.provider}/{summary.model_name} · questions: {summary.n_questions}</p>"
        + "".join(parts) + "</body></html>"
    )
    path.write_text(html, encoding="utf-8")
    return path

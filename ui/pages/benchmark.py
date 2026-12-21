"""Benchmark page: compare System A (single agent) and System B (multi-agent); blind human review."""

from __future__ import annotations

import hashlib

import streamlit as st

from config import get_settings
from evaluation.benchmark_runner import (
    BenchmarkRunner,
    list_benchmark_runs,
    load_run_records,
    save_human_review,
)
from evaluation.comparison import (
    ARCH_LABELS,
    METRIC_LABELS,
    QUALITY_METRICS,
    compare,
    efficiency_chart,
    per_question_chart,
    quality_chart,
)
from evaluation.metrics import load_questions
from models.evaluation import METRIC_PROVENANCE, HumanReviewScore
from services.report_service import ReportService
from ui.components.layout import page_header
from ui.state import open_research

page_header("Evaluation", "Benchmark: single agent vs. multi-agent")
st.caption(
    "System A (one agent, same tools) vs System B (six agents) on the same questions, same model, "
    "same search tools and the same budgets. Metrics show their provenance: deterministic, automatic "
    "lexical (TF-IDF heuristic), LLM-judge or human."
)

questions = {q.question_id: q for q in load_questions()}
runs = list_benchmark_runs()

# Step 1: start an offline demo run (live runs only from the CLI with --allow-live)
with st.expander("Run a benchmark", icon=":material/play_circle:", expanded=not runs):
    st.markdown(
        "Live benchmarks call paid APIs and must be started from the terminal after checking the budget:\n\n"
        "```bash\npython -m evaluation.benchmark_runner --provider gemini --dry-run\n"
        "python -m evaluation.benchmark_runner --provider gemini --allow-live\n```"
    )
    demo_n = st.slider("Questions in offline demo run", 1, len(questions), 3)
    if st.button("Run offline demo benchmark (mock providers)", icon=":material/science:"):
        runner = BenchmarkRunner(get_settings(), provider="mock", use_mock_search=True)
        with st.status("Running demo benchmark...", expanded=True) as status:
            result = runner.run(list(questions.values())[:demo_n], on_progress=lambda msg: st.write(msg.strip()))
            status.update(label=f"Demo benchmark {result.benchmark_run_id} finished", state="complete")
        st.rerun()

if not runs:
    st.info("No benchmark runs stored yet.", icon=":material/query_stats:")
    st.stop()

# Step 2: choose a run
labels = {
    r["benchmark_run_id"]: (
        f"{r['benchmark_run_id']} · {r['model_name']} · {r['results']} results"
        + (" · DEMO" if r["is_demo"] else "")
        + (f" · {r['human_reviews']} human reviews" if r["human_reviews"] else "")
    )
    for r in runs
}
run_id = st.selectbox("Benchmark run", list(labels), format_func=labels.get)
records = load_run_records(run_id)
if not records:
    st.warning("This run has no stored results.")
    st.stop()
summary = compare(records)

if summary.is_demo:
    st.warning(
        "Demo run with mock providers: pipeline verification only. Both systems share the same canned "
        "LLM responses, so quality metrics are not meaningful and must not be reported as findings.",
        icon=":material/science:",
    )

tab_compare, tab_questions, tab_review = st.tabs(["Comparison", "Per question", "Blind human review"])

# Step 3: aggregate comparison
with tab_compare:
    c = st.columns(3)
    c[0].metric("Questions", summary.n_questions)
    c[1].metric("Failed runs (A / B)", f"{summary.failed_runs.get('single_agent', 0)} / {summary.failed_runs.get('multi_agent', 0)}")
    reviewed = sum(r.human_review is not None for r in records)
    c[2].metric("Human reviews", f"{reviewed}/{len(records)}")
    st.caption(f"Model for both systems: `{summary.provider}/{summary.model_name}`")

    st.markdown("#### Quality metrics (mean ± std)")
    st.plotly_chart(quality_chart(summary), key="bench_quality")
    st.markdown("#### Efficiency")
    st.plotly_chart(efficiency_chart(summary), key="bench_efficiency")

    st.markdown("#### Paired comparison (B vs A on the same question)")
    st.dataframe(
        [
            {
                "metric": METRIC_LABELS[p.metric],
                "provenance": METRIC_PROVENANCE[p.metric].value,
                "better is": "higher" if p.higher_is_better else "lower",
                "A mean": p.mean_single,
                "B mean": p.mean_multi,
                "B − A": p.mean_difference,
                "B better": p.multi_better,
                "ties": p.ties,
                "B worse": p.multi_worse,
                "pairs": p.n_pairs,
                "sign test p": p.sign_test_p,
            }
            for p in summary.paired
        ],
        hide_index=True,
        column_config={k: st.column_config.NumberColumn(format="%.3f") for k in ("A mean", "B mean", "B − A", "sign test p")},
    )
    st.caption(
        "Sign test: exact two-sided binomial test on non-tied pairs. With few questions it has low power; "
        "a large p-value does not show that the systems are equal."
    )
    for title, scores in (("Human review (1-5)", summary.human_scores), ("LLM-as-a-judge (1-5, biased toward the judge model)", summary.judge_scores)):
        rated = [s for s in scores if s.n]
        if rated:
            st.markdown(f"#### {title}")
            st.dataframe(
                [{"score": s.score, "system": ARCH_LABELS[s.architecture], "n": s.n, "mean": s.mean} for s in rated],
                hide_index=True,
            )

# Step 4: per-question view
with tab_questions:
    metric = st.selectbox("Metric", QUALITY_METRICS, format_func=METRIC_LABELS.get)
    st.plotly_chart(per_question_chart(records, metric), key="bench_per_question")
    rows = sorted(records, key=lambda r: (r.question_id, r.architecture.value))
    st.dataframe(
        [
            {
                "question": r.question_id,
                "domain": r.domain,
                "system": ARCH_LABELS[r.architecture],
                "status": r.status,
                "coverage": r.metrics.topic_coverage,
                "citation validity": r.metrics.citation_validity,
                "evidence support": r.metrics.evidence_support,
                "unsupported": r.metrics.unsupported_claim_rate,
                "diversity": r.metrics.source_diversity,
                "sources": r.metrics.source_count,
                "time (s)": round(r.metrics.execution_time_seconds, 2),
                "API calls": r.metrics.api_calls,
                "tokens": r.metrics.total_tokens,
                "missing subtopics": ", ".join(r.metrics.missing_subtopics),
            }
            for r in rows
        ],
        hide_index=True,
    )
    choice = st.selectbox(
        "Open a benchmark session in Results",
        rows,
        format_func=lambda r: f"{r.question_id} · {ARCH_LABELS[r.architecture]}",
    )
    if st.button("Open session", icon=":material/open_in_new:"):
        open_research(choice.research_id)
        st.switch_page("ui/pages/results.py")

# Step 5: blind human review (systems are shown as Report 1 / Report 2 in a stable random order)
with tab_review:
    st.caption(
        "Reviewers see the two reports for one question without knowing which system wrote them. "
        "The order is randomized per question and stays fixed across visits."
    )
    question_id = st.selectbox(
        "Question", sorted({r.question_id for r in records}),
        format_func=lambda q: f"{q} · {questions[q].question if q in questions else ''}",
    )
    question = questions.get(question_id)
    pair = [r for r in records if r.question_id == question_id]
    seed = int(hashlib.sha256(f"{run_id}:{question_id}".encode()).hexdigest(), 16)
    if seed % 2:
        pair = list(reversed(pair))
    reviewer = st.text_input("Reviewer name (optional)", key="reviewer_name")
    if question:
        st.markdown(f"**Question:** {question.question}")

    report_service = ReportService()
    for position, record in enumerate(pair, start=1):
        snapshot = report_service.get_snapshot(record.research_id)
        with st.container(border=True):
            head, badge = st.columns([4, 1])
            head.markdown(f"### Report {position}")
            if record.human_review:
                badge.badge("Reviewed", icon=":material/check:", color="green")
            with st.expander("Read report", expanded=False):
                if snapshot and snapshot.report:
                    # Keep the review blind: the multi-agent Writer labels Critic notes, which would
                    # reveal the system. Only that label is neutralized; the content is unchanged.
                    st.markdown(
                        snapshot.report.markdown_content.replace("Critic note (heuristic): ", "Note: ")
                    )
                else:
                    st.error("No report was produced for this run.")
            existing = record.human_review
            with st.form(f"review_{record.evaluation_id}"):
                criteria_met: list[bool] = []
                if question:
                    st.markdown("**Evaluation criteria**")
                    for i, criterion in enumerate(question.evaluation_criteria):
                        default = bool(existing.criteria_met[i]) if existing and i < len(existing.criteria_met) else False
                        criteria_met.append(st.checkbox(criterion, value=default, key=f"crit_{record.evaluation_id}_{i}"))
                cols = st.columns(4)
                scores = {}
                for col, (field, label) in zip(cols, [
                    ("factual_grounding_score", "Factual grounding"), ("completeness_score", "Completeness"),
                    ("clarity_score", "Clarity"), ("citation_accuracy_score", "Citation accuracy"),
                ], strict=True):
                    scores[field] = col.slider(label, 1, 5, getattr(existing, field) if existing else 3,
                                               key=f"{field}_{record.evaluation_id}")
                notes = st.text_area("Notes", value=existing.notes if existing else "", key=f"notes_{record.evaluation_id}")
                if st.form_submit_button("Save review", type="primary", icon=":material/save:"):
                    if record.evaluation_id is None:
                        st.error("This result is not stored in the database; the review cannot be saved.")
                    else:
                        save_human_review(
                            record.evaluation_id,
                            HumanReviewScore(reviewer_name=reviewer, blind_review=True,
                                             criteria_met=criteria_met, notes=notes, **scores),
                        )
                        st.toast(f"Review for Report {position} saved.", icon=":material/check_circle:")
                        st.rerun()

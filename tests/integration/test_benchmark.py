"""Integration tests: single-agent baseline, benchmark runner, stored results, human review."""

from __future__ import annotations

import json

import pytest

from config import Settings
from evaluation.benchmark_runner import (
    BenchmarkRunner,
    LiveRunNotAllowed,
    list_benchmark_runs,
    load_run_records,
    save_human_review,
)
from evaluation.comparison import compare
from evaluation.metrics import load_questions
from models.evaluation import ArchitectureType, HumanReviewScore
from models.research import AgentName
from services.report_service import ReportService
from services.research_service import ResearchService, build_research_components, build_research_config
from workflows.single_agent_graph import build_single_agent_graph

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("isolated_db")]


def test_single_agent_baseline_uses_same_tools_without_critic(isolated_settings: Settings) -> None:
    components = build_research_components(isolated_settings, provider="mock")
    config = build_research_config(isolated_settings, query="Post-quantum cryptography migration", depth="quick",
                                   llm_provider="mock", llm_model=components.model_name)
    snapshot = ResearchService(
        components, settings=isolated_settings, graph_builder=build_single_agent_graph,
        architecture=ArchitectureType.SINGLE_AGENT,
    ).run(config)

    assert snapshot.architecture == ArchitectureType.SINGLE_AGENT
    assert snapshot.report is not None and snapshot.report.citation_validation.is_valid
    assert [r.agent_name for r in snapshot.agent_executions] == [AgentName.SINGLE_AGENT]
    assert snapshot.iterations == []  # no Critic loop
    assert snapshot.api_usage.llm_calls == 2
    assert snapshot.total_sources <= config.target_total_sources
    assert ReportService().get_snapshot(config.research_id).architecture == ArchitectureType.SINGLE_AGENT


def test_benchmark_runner_offline_end_to_end(isolated_settings: Settings, tmp_path) -> None:
    questions = load_questions()[:2]
    runner = BenchmarkRunner(isolated_settings, provider="mock", output_root=tmp_path / "bench", llm_judge=True)
    messages: list[str] = []
    result = runner.run(questions, on_progress=messages.append)

    assert len(result.records) == 4
    assert {(r.question_id, r.architecture) for r in result.records} == {
        (q.question_id, a) for q in questions for a in ArchitectureType
    }
    # counterbalanced order: Q1 runs A first, Q2 runs B first
    assert [r.architecture for r in result.records] == [
        ArchitectureType.SINGLE_AGENT, ArchitectureType.MULTI_AGENT,
        ArchitectureType.MULTI_AGENT, ArchitectureType.SINGLE_AGENT,
    ]
    assert all(r.is_demo and r.status == "completed" for r in result.records)
    assert all(r.llm_judge is not None for r in result.records)
    assert result.summary.is_demo
    assert any("========== Question 1/2" in m for m in messages)

    out = result.output_dir
    assert (out / "comparison.md").read_text(encoding="utf-8").count("DEMO RUN") == 1
    payload = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert payload["manifest"]["is_demo"] is True and len(payload["records"]) == 4
    assert (out / "comparison.html").exists()

    # Stored results can be reloaded and reviewed by a human
    runs = list_benchmark_runs()
    assert runs[0]["benchmark_run_id"] == result.benchmark_run_id and runs[0]["is_demo"]
    stored = load_run_records(result.benchmark_run_id)
    assert len(stored) == 4
    assert stored[0].metrics.model_dump() == next(
        r for r in result.records if r.research_id == stored[0].research_id
    ).metrics.model_dump()

    target = stored[0]
    assert save_human_review(target.evaluation_id, HumanReviewScore(reviewer_name="TA", clarity_score=5))
    reloaded = load_run_records(result.benchmark_run_id)
    reviewed = next(r for r in reloaded if r.evaluation_id == target.evaluation_id)
    assert reviewed.human_review.clarity_score == 5
    summary = compare(reloaded)
    assert any(s.n == 1 and s.score == "clarity_score" for s in summary.human_scores)
    assert list_benchmark_runs()[0]["human_reviews"] == 1


def test_live_benchmark_requires_explicit_authorization(isolated_settings: Settings) -> None:
    runner = BenchmarkRunner(isolated_settings, provider="gemini")
    with pytest.raises(LiveRunNotAllowed, match="--allow-live"):
        runner.run(load_questions()[:1])
    plan = runner.plan(load_questions(), list(ArchitectureType))
    assert plan["research_runs"] == 24 and plan["live_api_calls"] is True

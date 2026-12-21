"""Stopping a research ends it at once and keeps its data; continuing it runs only what is missing."""

from __future__ import annotations

import threading
import time

import pytest

from database.database import get_session
from database.repositories import ResearchRepository
from models.research import ResearchConfig, ResearchDepth
from models.session import SessionStatus
from providers.alternative_providers import MockLLMProvider
from services.research_job import ResearchJob
from services.research_service import ResearchComponents, ResearchService
from tools.academic_search import MockAcademicSearchClient
from tools.web_search import MockWebSearchClient

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("isolated_db")]


class BlockingLLM(MockLLMProvider):
    """Waits inside one chosen call, like a slow LLM server."""

    def __init__(self, block_on: str) -> None:
        super().__init__(auto_demo=True)
        self.block_on = block_on
        self.reached, self.release = threading.Event(), threading.Event()
        self.schemas: list[str] = []

    def generate_structured(self, prompt, schema, system_prompt=None):
        self.schemas.append(schema.__name__)
        if schema.__name__ == self.block_on:
            self.reached.set()
            self.release.wait(30)
        return super().generate_structured(prompt, schema, system_prompt)


def _start(llm: BlockingLLM) -> ResearchJob:
    components = ResearchComponents(llm, MockWebSearchClient(), MockAcademicSearchClient(), True, True)
    config = ResearchConfig(query="Solid-state battery barriers", depth=ResearchDepth.QUICK, llm_provider="mock")
    return ResearchJob(ResearchService(components), config).start()


def test_stop_returns_at_once_and_saves_the_collected_sources() -> None:
    llm = BlockingLLM("AnalysisResult")
    job = _start(llm)
    assert llm.reached.wait(30)
    before = time.monotonic()
    job.stop()
    assert time.monotonic() - before < 3
    assert job.done and job.snapshot is not None
    assert job.snapshot.stopped_by_user and job.snapshot.status == SessionStatus.FAILED
    assert job.snapshot.total_sources > 0 and job.snapshot.report is None

    with get_session() as db:
        repo = ResearchRepository(db)
        assert repo.get_snapshot(job.config.research_id).total_sources == job.snapshot.total_sources
        assert repo.list_summaries()[0].stopped_by_user

    # The agent that was waiting finishes, but no further agent calls the LLM
    llm.release.set()
    graph = next((th for th in threading.enumerate() if th.name == "research-graph"), None)
    if graph:
        graph.join(10)
        assert not graph.is_alive()
    assert "CriticFeedback" not in llm.schemas and "_WriterDraft" not in llm.schemas


def test_stop_during_parallel_search_keeps_the_agent_that_already_finished() -> None:
    llm = BlockingLLM("_AcademicEvidenceBatch")
    job = _start(llm)
    assert llm.reached.wait(30)
    deadline = time.monotonic() + 20
    while not any(e.node == "web_research" and e.executions for e in job.events) and time.monotonic() < deadline:
        time.sleep(0.02)
    job.stop()
    llm.release.set()
    assert job.snapshot is not None and job.snapshot.web_sources and not job.snapshot.academic_sources


def test_run_without_stop_finishes_normally() -> None:
    job = _start(BlockingLLM("nothing"))
    assert job.wait(60)
    assert job.snapshot.status == SessionStatus.COMPLETED and not job.snapshot.stopped_by_user


def _continue(research_id: str, llm: BlockingLLM) -> ResearchJob:
    with get_session() as db:
        stored = ResearchRepository(db).get_snapshot(research_id)  # as after an app restart
    components = ResearchComponents(llm, MockWebSearchClient(), MockAcademicSearchClient(), True, True)
    config = ResearchConfig.model_validate(stored.config)
    job = ResearchJob(ResearchService(components), config, resume_from=stored).start()
    assert job.wait(60) and job.error is None
    return job


@pytest.mark.parametrize(("blocked", "expected"), [
    ("ResearchPlan", ["ResearchPlan", "_AcademicEvidenceBatch", "_WebEvidenceBatch", "AnalysisResult", "CriticFeedback", "_WriterDraft"]),
    ("_AcademicEvidenceBatch", ["_AcademicEvidenceBatch", "AnalysisResult", "CriticFeedback", "_WriterDraft"]),
    ("AnalysisResult", ["AnalysisResult", "CriticFeedback", "_WriterDraft"]),
    ("CriticFeedback", ["CriticFeedback", "_WriterDraft"]),
    ("_WriterDraft", ["_WriterDraft"]),
])
def test_continue_runs_only_the_unfinished_agents(blocked, expected) -> None:
    first = BlockingLLM(blocked)
    job = _start(first)
    assert first.reached.wait(30)
    if blocked == "_AcademicEvidenceBatch":
        deadline = time.monotonic() + 20
        while not any(e.node == "web_research" and e.executions for e in job.events) and time.monotonic() < deadline:
            time.sleep(0.02)
    job.stop()
    first.release.set()
    assert job.snapshot.can_resume

    second = BlockingLLM("nothing")
    done = _continue(job.config.research_id, second).snapshot
    assert sorted(second.schemas) == sorted(expected)
    assert done.status == SessionStatus.COMPLETED and done.report is not None
    assert done.research_id == job.config.research_id
    assert not done.stopped_by_user and not done.can_resume
    assert done.web_sources and done.academic_sources
    assert done.report.citation_validation.is_valid
    assert done.api_usage.llm_calls == 6  # both parts together equal one complete run
    with get_session() as db:
        assert ResearchRepository(db).count() == 1


class RefiningLLM(BlockingLLM):
    """The Critic asks for one more search round; the second analysis can be blocked."""

    def generate_structured(self, prompt, schema, system_prompt=None):
        if schema.__name__ == "AnalysisResult" and self.schemas.count("CriticFeedback") == 1 and self.block_on == "second":
            self.reached.set()
            self.release.wait(30)
        result, response = super().generate_structured(prompt, schema, system_prompt)
        if schema.__name__ == "CriticFeedback" and self.schemas.count("CriticFeedback") == 1 and self.block_on == "second":
            result = result.model_copy(update={
                "approved": False, "requires_additional_research": True, "additional_web_queries": ["battery cost 2026"],
            })
        return result, response


def test_continue_in_the_second_round_keeps_the_round_number() -> None:
    first = RefiningLLM("second")
    job = _start(first)
    assert first.reached.wait(30)
    job.stop()
    first.release.set()

    second = BlockingLLM("nothing")
    done = _continue(job.config.research_id, second).snapshot
    assert second.schemas == ["AnalysisResult", "CriticFeedback", "_WriterDraft"]
    assert done.status == SessionStatus.COMPLETED
    assert done.retry_count == 1 and [it.iteration for it in done.iterations] == [1, 2]


def test_completed_research_cannot_be_continued() -> None:
    job = _start(BlockingLLM("nothing"))
    assert job.wait(60)
    assert not job.snapshot.can_resume
    with pytest.raises(ValueError, match="cannot be continued"):
        job.service.run(job.config, resume_from=job.snapshot)

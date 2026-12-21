"""ResearchService: build runtime components, run the LangGraph workflow, persist results.

The service is shared by the CLI and the Streamlit UI:

    components = build_research_components(settings, provider="mock")
    config = build_research_config(settings, query="...", llm_model=components.model_name)
    snapshot = ResearchService(components).run(config, on_event=print)

Progress events are derived from real LangGraph task start/finish events
(``stream_mode=["tasks", "updates", "values"]``); nothing is simulated.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from langgraph.graph.state import CompiledStateGraph

from config import DEFAULT_MODELS_BY_PROVIDER, Settings, get_settings
from database.database import get_session, init_db
from database.repositories import ResearchRepository
from models.evaluation import ArchitectureType
from models.research import (
    AgentExecutionRecord,
    AgentName,
    ApiUsageStats,
    OutputLanguage,
    ResearchConfig,
    ResearchDepth,
)
from models.session import STOPPED_MESSAGE, IterationRecord, ResearchSnapshot, SessionStatus
from providers.alternative_providers import MockLLMProvider
from providers.llm_provider import BaseLLMProvider
from providers.fallback_provider import FallbackLLMProvider
from providers.provider_factory import create_llm_provider
from tools.academic_search import (
    ArxivSearchClient,
    BaseAcademicSearchClient,
    CompositeAcademicSearchClient,
    MockAcademicSearchClient,
    OpenAlexSearchClient,
)
from tools.web_search import BaseWebSearchClient, MockWebSearchClient, TavilyWebSearchClient
from workflows.research_graph import build_multi_agent_research_graph
from workflows.resume import build_resume_state
from workflows.state import create_initial_state, merge_update

logger = logging.getLogger("researchai.services.research")

GraphBuilder = Callable[
    [BaseLLMProvider, BaseWebSearchClient, BaseAcademicSearchClient], CompiledStateGraph
]

NODE_TO_AGENT: dict[str, AgentName] = {
    "planner": AgentName.PLANNER,
    "web_research": AgentName.WEB_RESEARCH,
    "academic_research": AgentName.ACADEMIC_RESEARCH,
    "analysis": AgentName.ANALYSIS,
    "critic": AgentName.CRITIC,
    "writer": AgentName.WRITER,
    "single_agent": AgentName.SINGLE_AGENT,
}


# ---------------------------------------------------------------------------
# Runtime component wiring
# ---------------------------------------------------------------------------


@dataclass
class ResearchComponents:
    """External service clients injected into the research workflow."""

    llm_provider: BaseLLMProvider
    web_search_client: BaseWebSearchClient
    academic_search_client: BaseAcademicSearchClient
    uses_mock_llm: bool = False
    uses_mock_search: bool = False

    @property
    def provider_name(self) -> str:
        return self.llm_provider.provider_name

    @property
    def model_name(self) -> str:
        return self.llm_provider.model_name

    @property
    def is_demo(self) -> bool:
        """True when any mock provider is active (results are not real research)."""
        return self.uses_mock_llm or self.uses_mock_search


def build_research_components(
    settings: Settings | None = None,
    *,
    provider: str | None = None,
    model: str | None = None,
    use_mock_search: bool = False,
    include_openalex: bool | None = None,
) -> ResearchComponents:
    """Create LLM and search clients from settings. The mock LLM implies mock search."""
    cfg = settings or get_settings()
    selected = (provider or cfg.llm_provider).strip().lower()

    if selected == "mock":
        llm: BaseLLMProvider = MockLLMProvider(
            model=model or DEFAULT_MODELS_BY_PROVIDER["mock"], auto_demo=True
        )
        use_mock_search = True
    else:
        llm = create_llm_provider(settings=cfg, provider=selected, model=model)
        backup = cfg.llm_fallback_provider
        if backup and backup != selected and cfg.has_provider_credentials(backup):
            llm = FallbackLLMProvider(
                [llm, create_llm_provider(settings=cfg, provider=backup, model=cfg.llm_fallback_model)]
            )

    if use_mock_search:
        web_client: BaseWebSearchClient = MockWebSearchClient()
        academic_client: BaseAcademicSearchClient = MockAcademicSearchClient()
    else:
        web_client = TavilyWebSearchClient(
            api_key=cfg.get_secret_value("tavily_api_key"),
            timeout_seconds=cfg.request_timeout_seconds,
            max_retries=cfg.max_backoff_retries,
        )
        arxiv = ArxivSearchClient(max_retries=cfg.max_backoff_retries)
        openalex_enabled = cfg.enable_openalex if include_openalex is None else include_openalex
        if openalex_enabled:
            academic_client = CompositeAcademicSearchClient(
                [
                    arxiv,
                    OpenAlexSearchClient(
                        email=cfg.openalex_email,
                        timeout_seconds=cfg.request_timeout_seconds,
                    ),
                ]
            )
        else:
            academic_client = arxiv

    return ResearchComponents(
        llm_provider=llm,
        web_search_client=web_client,
        academic_search_client=academic_client,
        uses_mock_llm=selected == "mock",
        uses_mock_search=use_mock_search,
    )


def build_research_config(
    settings: Settings | None = None,
    *,
    query: str,
    depth: str | ResearchDepth | None = None,
    language: str | OutputLanguage | None = None,
    include_academic: bool | None = None,
    include_openalex: bool | None = None,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    max_retries: int | None = None,
) -> ResearchConfig:
    """Create a validated ResearchConfig whose limits come from the depth mode profile."""
    cfg = settings or get_settings()
    depth_value = ResearchDepth(depth or cfg.default_research_depth)
    profile = cfg.get_mode_profile(depth_value.value, max_retries_override=max_retries)  # type: ignore[arg-type]
    provider = (llm_provider or cfg.llm_provider).lower()
    return ResearchConfig(
        query=query,
        depth=depth_value,
        language=OutputLanguage(language or cfg.default_output_language),
        include_academic=cfg.enable_academic_search if include_academic is None else include_academic,
        include_openalex=cfg.enable_openalex if include_openalex is None else include_openalex,
        llm_provider=provider,  # type: ignore[arg-type]
        llm_model=llm_model or DEFAULT_MODELS_BY_PROVIDER.get(provider, cfg.llm_model),
        max_subtopics=profile.max_initial_subtopics,
        max_web_queries=profile.max_initial_web_queries,
        max_academic_queries=profile.max_initial_academic_queries,
        target_total_sources=profile.target_total_sources,
        max_retries=profile.max_refinement_attempts,
        max_api_calls=profile.max_api_calls,
        max_tokens=profile.max_tokens,
    )


# ---------------------------------------------------------------------------
# Workflow progress events
# ---------------------------------------------------------------------------


class WorkflowEventType(str, Enum):
    NODE_STARTED = "node_started"
    NODE_COMPLETED = "node_completed"
    NODE_FAILED = "node_failed"
    WORKFLOW_COMPLETED = "workflow_completed"
    WORKFLOW_FAILED = "workflow_failed"


@dataclass(frozen=True)
class WorkflowEvent:
    """A real execution event emitted while the LangGraph workflow runs."""

    type: WorkflowEventType
    node: str
    agent: AgentName | None = None
    iteration: int | None = None
    executions: tuple[AgentExecutionRecord, ...] = ()
    message: str = ""
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


EventCallback = Callable[[WorkflowEvent], None]


# ---------------------------------------------------------------------------
# State -> snapshot conversion
# ---------------------------------------------------------------------------


def build_snapshot_from_state(
    state: dict[str, Any],
    config: ResearchConfig,
    *,
    status: SessionStatus,
    duration_sec: float | None,
    architecture: ArchitectureType = ArchitectureType.MULTI_AGENT,
    extra_errors: list[str] | None = None,
    settings: Settings | None = None,
    is_demo: bool = False,
) -> ResearchSnapshot:
    """Convert a (possibly partial) LangGraph ResearchState into a ResearchSnapshot."""
    cfg = settings or get_settings()
    usage_raw = dict(state.get("api_usage") or {})
    usage = ApiUsageStats(
        llm_calls=int(usage_raw.get("llm_calls", 0)),
        web_search_calls=int(usage_raw.get("web_search_calls", 0)),
        academic_search_calls=int(usage_raw.get("academic_search_calls", 0)),
        prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
        completion_tokens=int(usage_raw.get("completion_tokens", 0)),
        total_tokens=int(usage_raw.get("total_tokens", 0)),
    )
    if usage.prompt_tokens or usage.completion_tokens:
        usage.estimated_cost_usd = cfg.estimate_cost_usd(usage.prompt_tokens, usage.completion_tokens)

    iterations_by_number: dict[int, IterationRecord] = {}
    for item in state.get("iteration_history") or []:
        number = int(item.get("iteration", 1))
        iterations_by_number[number] = IterationRecord(
            iteration=number,
            overall_quality_score=float(item.get("overall_quality_score", 0.0)),
            topic_coverage_score=float(item.get("topic_coverage_score", 0.0)),
            evidence_support_score=float(item.get("evidence_support_score", 0.0)),
            source_diversity_score=float(item.get("source_diversity_score", 0.0)),
            approved=bool(item.get("approved", False)),
            requires_additional_research=bool(item.get("requires_additional_research", False)),
            feedback=item.get("feedback") or None,
        )

    error_logs = list(state.get("error_logs") or [])
    for err in extra_errors or []:
        if err not in error_logs:
            error_logs.append(err)
    # Provider exceptions end up here; never store or display an API key they might echo
    error_logs = [cfg.redact(err) for err in error_logs]

    started = state.get("started_at") or datetime.now(timezone.utc)
    completed = state.get("completed_at")
    if completed is None and status in (SessionStatus.COMPLETED, SessionStatus.FAILED):
        completed = datetime.now(timezone.utc)

    return ResearchSnapshot(
        research_id=config.research_id,
        query=config.query,
        objective=state.get("research_objective") or None,
        depth=config.depth,
        language=config.language,
        status=status,
        architecture=architecture,
        llm_provider=config.llm_provider,
        model_name=config.llm_model,
        include_academic=config.include_academic,
        is_demo=is_demo,
        config=config.model_dump(mode="json"),
        plan=state.get("research_plan"),
        web_sources=list(state.get("web_sources") or []),
        academic_sources=list(state.get("academic_sources") or []),
        evidence=list(state.get("extracted_evidence") or []),
        analysis=state.get("analysis_result"),
        iterations=[iterations_by_number[k] for k in sorted(iterations_by_number)],
        quality_assessment=dict(state.get("quality_assessment") or {}),
        agent_executions=list(state.get("agent_executions") or []),
        api_usage=usage,
        error_logs=error_logs,
        report=state.get("final_report"),
        retry_count=int(state.get("retry_count", 0)),
        total_duration_sec=round(duration_sec, 4) if duration_sec is not None else None,
        created_at=started,
        completed_at=completed,
    )


# ---------------------------------------------------------------------------
# Stopping a run
# ---------------------------------------------------------------------------


class ResearchStopped(RuntimeError):
    """Raised instead of a new API call after the user stopped the research."""


class _StopGuard:
    """Wraps an API client: after a stop request no new API call is started."""

    _GUARDED = ("generate", "generate_structured", "search")

    def __init__(self, client: Any, is_stopped: Callable[[], bool]) -> None:
        self._client = client
        self._is_stopped = is_stopped

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._client, name)
        if name not in self._GUARDED:
            return attribute

        def call(*args: Any, **kwargs: Any) -> Any:
            if self._is_stopped():
                raise ResearchStopped("Research was stopped by the user.")
            return attribute(*args, **kwargs)

        return call


# ---------------------------------------------------------------------------
# ResearchService
# ---------------------------------------------------------------------------


class ResearchService:
    """Run the multi-agent workflow, stream real progress events, and persist the outcome."""

    def __init__(
        self,
        components: ResearchComponents,
        *,
        persist: bool = True,
        settings: Settings | None = None,
        graph_builder: GraphBuilder | None = None,
        architecture: ArchitectureType = ArchitectureType.MULTI_AGENT,
    ) -> None:
        self.components = components
        self.persist = persist
        self.settings = settings or get_settings()
        self.architecture = architecture
        builder = graph_builder or build_multi_agent_research_graph
        self._stop_event: threading.Event | None = None
        self._graph = builder(
            _StopGuard(components.llm_provider, self._is_stopped),  # type: ignore[arg-type]
            _StopGuard(components.web_search_client, self._is_stopped),  # type: ignore[arg-type]
            _StopGuard(components.academic_search_client, self._is_stopped),  # type: ignore[arg-type]
        )

    def _is_stopped(self) -> bool:
        return self._stop_event is not None and self._stop_event.is_set()

    def _stream(self, initial_state: Any) -> Iterator[tuple[str, Any]]:
        """Yield LangGraph stream chunks; end at once when a stop is requested.

        An agent can wait minutes for an LLM answer, so with a stop event the graph runs in a
        helper thread and this generator only waits for its next chunk or the stop request.
        """
        modes = ["tasks", "updates", "values"]
        if self._stop_event is None:
            yield from self._graph.stream(initial_state, stream_mode=modes)
            return

        chunks: queue.Queue[Any] = queue.Queue()
        finished = object()

        def pump() -> None:
            try:
                for item in self._graph.stream(initial_state, stream_mode=modes):
                    if self._is_stopped():
                        break
                    chunks.put(item)
                chunks.put(finished)
            except Exception as exc:
                chunks.put(exc)

        threading.Thread(target=pump, name="research-graph", daemon=True).start()
        while not self._is_stopped():
            try:
                item = chunks.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is finished:
                return
            if isinstance(item, Exception):
                raise item
            yield item

        # An agent may have finished just before the stop; keep its result too
        while not chunks.empty():
            item = chunks.get_nowait()
            if item is finished or isinstance(item, Exception):
                return
            yield item

    @staticmethod
    def _emit(callback: EventCallback | None, event: WorkflowEvent) -> None:
        if callback is None:
            return
        try:
            callback(event)
        except Exception:  # A UI rendering error must never abort the research run.
            logger.exception("Workflow event callback failed for %s", event.node)

    def _persist(self, snapshot: ResearchSnapshot) -> list[str]:
        """Persist a snapshot; return warnings. Failures are reported, never swallowed."""
        if not self.persist:
            return []
        try:
            init_db()
            with get_session() as db:
                return ResearchRepository(db).save_snapshot(snapshot)
        except Exception as exc:
            logger.exception("Failed to persist research session %s", snapshot.research_id)
            return [f"Persistence error: research session could not be saved ({exc})."]

    def run(
        self,
        config: ResearchConfig,
        on_event: EventCallback | None = None,
        stop_event: threading.Event | None = None,
        resume_from: ResearchSnapshot | None = None,
    ) -> ResearchSnapshot:
        """Execute the workflow for ``config`` and return the resulting snapshot.

        Setting ``stop_event`` ends the run at once; what was collected so far is saved.
        ``resume_from`` continues that unfinished session (same research ID) instead of starting again.
        """
        self._stop_event = stop_event
        start = time.monotonic()
        initial_state = build_resume_state(config, resume_from) if resume_from else create_initial_state(config)
        earlier_seconds = (resume_from.total_duration_sec or 0.0) if resume_from else 0.0

        running = build_snapshot_from_state(
            dict(initial_state),
            config,
            status=SessionStatus.RUNNING,
            duration_sec=None,
            architecture=self.architecture,
            settings=self.settings,
            is_demo=self.components.is_demo,
        )
        startup_warnings = self._persist(running)

        latest_state: dict[str, Any] = dict(initial_state)
        unmerged: list[dict[str, Any]] = []  # agent outputs since the last full state
        workflow_error: str | None = None
        try:
            for mode, chunk in self._stream(initial_state):
                if mode == "values":
                    latest_state = dict(chunk)
                    unmerged.clear()
                elif mode == "tasks":
                    self._handle_task_event(chunk, on_event)
                elif mode == "updates":
                    self._handle_update_event(chunk, on_event)
                    unmerged.extend(u for u in chunk.values() if isinstance(u, dict))
        except Exception as exc:
            workflow_error = f"Workflow execution failed: {type(exc).__name__}: {exc}"
            logger.exception("Research workflow failed for %s", config.research_id)

        duration = earlier_seconds + time.monotonic() - start
        for update in unmerged:
            latest_state = merge_update(latest_state, update)
        has_report = latest_state.get("final_report") is not None
        status = (
            SessionStatus.COMPLETED if has_report and workflow_error is None else SessionStatus.FAILED
        )
        extra = list(startup_warnings)
        llm = self.components.llm_provider
        if isinstance(llm, FallbackLLMProvider):
            extra.extend(f"LLM fallback: {note}" for note in llm.events)
        if workflow_error:
            extra.append(workflow_error)
        if not has_report and self._is_stopped():
            extra.append(STOPPED_MESSAGE)
        elif not has_report and workflow_error is None:
            extra.append("Workflow finished without producing a final report.")

        snapshot = build_snapshot_from_state(
            latest_state,
            config,
            status=status,
            duration_sec=duration,
            architecture=self.architecture,
            extra_errors=extra,
            settings=self.settings,
            is_demo=self.components.is_demo,
        )
        persist_warnings = self._persist(snapshot)
        if persist_warnings:
            snapshot = snapshot.model_copy(
                update={"error_logs": snapshot.error_logs + [w for w in persist_warnings if w not in snapshot.error_logs]}
            )

        final_type = (
            WorkflowEventType.WORKFLOW_COMPLETED
            if status == SessionStatus.COMPLETED
            else WorkflowEventType.WORKFLOW_FAILED
        )
        self._emit(
            on_event,
            WorkflowEvent(
                type=final_type,
                node="workflow",
                message=workflow_error or f"Research finished with status '{status.value}'.",
            ),
        )
        return snapshot

    def _handle_task_event(self, chunk: dict[str, Any], on_event: EventCallback | None) -> None:
        node = str(chunk.get("name", ""))
        agent = NODE_TO_AGENT.get(node)
        if agent is None:
            return  # internal bridge nodes (e.g. refine_dispatch) are not agents
        if "input" in chunk:
            task_input = chunk.get("input") or {}
            iteration = task_input.get("iteration") if isinstance(task_input, dict) else None
            self._emit(
                on_event,
                WorkflowEvent(
                    type=WorkflowEventType.NODE_STARTED,
                    node=node,
                    agent=agent,
                    iteration=iteration,
                    message=f"{agent.value} started.",
                ),
            )
        elif chunk.get("error"):
            self._emit(
                on_event,
                WorkflowEvent(
                    type=WorkflowEventType.NODE_FAILED,
                    node=node,
                    agent=agent,
                    message=f"{agent.value} raised: {chunk['error']}",
                ),
            )

    def _handle_update_event(self, chunk: dict[str, Any], on_event: EventCallback | None) -> None:
        for node, update in chunk.items():
            agent = NODE_TO_AGENT.get(node)
            if agent is None or not isinstance(update, dict):
                continue
            executions = tuple(update.get("agent_executions") or ())
            failed = any(rec.status.value == "failed" for rec in executions)
            iteration = executions[-1].iteration if executions else None
            summary = executions[-1].output_summary if executions else ""
            self._emit(
                on_event,
                WorkflowEvent(
                    type=WorkflowEventType.NODE_FAILED if failed else WorkflowEventType.NODE_COMPLETED,
                    node=node,
                    agent=agent,
                    iteration=iteration,
                    executions=executions,
                    message=summary,
                ),
            )

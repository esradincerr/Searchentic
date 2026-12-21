"""Agent Activity panel: live status cards driven by real LangGraph workflow events."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Iterable
from datetime import datetime

import streamlit as st

from models.research import AgentExecutionRecord, AgentName
from services.research_service import WorkflowEvent, WorkflowEventType
from tools.localization import t, translate_message

AGENTS: list[tuple[AgentName, str, str]] = [
    (AgentName.PLANNER, "Planner", ":material/account_tree:"),
    (AgentName.WEB_RESEARCH, "Web Research", ":material/public:"),
    (AgentName.ACADEMIC_RESEARCH, "Academic Research", ":material/school:"),
    (AgentName.ANALYSIS, "Analysis", ":material/insights:"),
    (AgentName.CRITIC, "Critic", ":material/fact_check:"),
    (AgentName.WRITER, "Writer", ":material/edit_note:"),
]

AGENT_ROLES: dict[AgentName, str] = {
    AgentName.PLANNER: "splits the question",
    AgentName.WEB_RESEARCH: "searches the web",
    AgentName.ACADEMIC_RESEARCH: "searches arXiv",
    AgentName.ANALYSIS: "synthesizes evidence",
    AgentName.CRITIC: "checks quality",
    AgentName.WRITER: "writes the report",
}

# Status -> (label, badge color, icon). Status always ships with an icon + text label.
STATUS_STYLE: dict[str, tuple[str, str, str]] = {
    "pending": ("Pending", "gray", ":material/schedule:"),
    "running": ("Running", "blue", ":material/progress_activity:"),
    "completed": ("Completed", "green", ":material/check_circle:"),
    "skipped": ("Skipped", "gray", ":material/block:"),
    "failed": ("Failed", "red", ":material/error:"),
}


@dataclass
class AgentCard:
    """Display state of one agent."""

    status: str = "pending"
    task: str = "Waiting for upstream agents."
    duration_sec: float = 0.0
    sources: int | None = None
    iteration: int | None = None
    summary: str = ""
    runs: int = 0


@dataclass
class ActivityState:
    cards: dict[AgentName, AgentCard] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)
    iteration: int = 1
    finished: bool = False


def _initial_state(include_academic: bool) -> ActivityState:
    state = ActivityState(cards={name: AgentCard() for name, _, _ in AGENTS})
    if not include_academic:
        state.cards[AgentName.ACADEMIC_RESEARCH] = AgentCard(
            status="skipped", task="Academic search disabled for this run."
        )
    return state


def _apply_record(card: AgentCard, rec: AgentExecutionRecord) -> None:
    card.status = rec.status.value
    card.task = rec.current_task or card.task
    card.duration_sec += rec.duration_seconds
    card.iteration = rec.iteration
    card.summary = rec.output_summary
    if rec.agent_name in (AgentName.WEB_RESEARCH, AgentName.ACADEMIC_RESEARCH, AgentName.WRITER):
        card.sources = rec.sources_collected


def render_cards(state: ActivityState, language: str = "en") -> None:
    """Draw the progress bar and the six agent cards in the report language."""
    done = sum(1 for c in state.cards.values() if c.status in ("completed", "skipped", "failed"))
    running = [t(label, language) for name, label, _ in AGENTS if state.cards[name].status == "running"]
    label = (
        t("Research finished", language)
        if state.finished
        else (
            f"{t('Iteration', language)} {state.iteration} · {t('running', language)}: "
            f"{', '.join(running) or t('waiting', language)}"
        )
    )
    percent = int(100 * done / len(AGENTS))
    cards_html: list[str] = []
    for step, (name, title, _icon) in enumerate(AGENTS, start=1):
        card = state.cards[name]
        status_label = STATUS_STYLE.get(card.status, STATUS_STYLE["pending"])[0]
        summary_text = translate_message(card.summary, language)
        facts = [f"{card.duration_sec:.1f}s"]
        if card.iteration is not None:
            facts.append(f"{t('iteration', language)} {card.iteration}")
        if card.sources is not None:
            facts.append(f"{card.sources} {t('source(s)', language)}")
        if card.runs > 1:
            facts.append(f"{card.runs} {t('runs', language)}")
        summary = f'<div class="a-summary">{_escape(summary_text[:220])}</div>' if summary_text else ""
        cards_html.append(
            f'<div class="rai-agent s-{card.status}">'
            f'<div class="a-head"><div class="a-role">{t("Agent", language)} {step} · {t(AGENT_ROLES[name], language)}</div>'
            f'<span class="rai-pill p-{card.status}" style="--c: var(--st-{card.status})">'
            f'<span class="dot"></span>{t(status_label, language)}</span></div>'
            f'<div class="a-name">{t(title, language)}</div>'
            f'<div class="a-task">{_escape(translate_message(card.task, language))}</div>'
            f'<div class="a-facts">{" · ".join(facts)}</div>{summary}</div>'
        )
    st.html(
        f'<div class="rai-progress-head"><span class="p-label">{_escape(label)}</span>'
        f'<span class="p-count">{done}/{len(AGENTS)} {t("agents done", language)}</span></div>'
        f'<div class="rai-bar"><span style="width:{percent}%"></span></div>'
        f'<div class="rai-agents">{"".join(cards_html)}</div>'
    )


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class AgentActivityPanel:
    """Callable event handler that re-renders the agent cards on every workflow event."""

    def __init__(
        self,
        include_academic: bool,
        language: str = "en",
        events: Iterable[WorkflowEvent] = (),
        earlier: list[AgentExecutionRecord] | None = None,
    ) -> None:
        self.language = language
        # A continued run starts with the agents that had already finished
        self.state = state_from_executions(earlier or [], include_academic)
        self.state.finished = False
        self._cards_slot = st.empty()
        self._log_slot = st.empty()
        for event in events:
            self.apply(event)
        self.render()

    def __call__(self, event: WorkflowEvent) -> None:
        self.apply(event)
        self.render()

    def apply(self, event: WorkflowEvent) -> None:
        """Update the card states without drawing."""
        stamp = event.timestamp.astimezone().strftime("%H:%M:%S")
        if event.agent is not None:
            card = self.state.cards[event.agent]
            title = t(next(label for n, label, _ in AGENTS if n == event.agent), self.language)
            if event.type == WorkflowEventType.NODE_STARTED:
                if event.iteration:
                    self.state.iteration = max(self.state.iteration, event.iteration)
                card.status = "running"
                card.runs += 1
                card.iteration = event.iteration or card.iteration
                card.task = "Working..."
                self.state.log.append(f"{stamp}  {title} {t('started', self.language)} ({t('iteration', self.language)} {event.iteration or '-'})")
            else:
                for rec in event.executions:
                    _apply_record(card, rec)
                if event.type == WorkflowEventType.NODE_FAILED:
                    card.status = "failed"
                verb = t("failed" if card.status == "failed" else "finished", self.language)
                message = translate_message(event.message, self.language)
                self.state.log.append(f"{stamp}  {title} {verb}: {message[:140]}")
        else:
            self.state.finished = True
            self.state.log.append(f"{stamp}  {translate_message(event.message, self.language)}")

    def render(self) -> None:
        with self._cards_slot.container():
            render_cards(self.state, self.language)
        with self._log_slot.container():
            with st.expander(t("Execution log (live workflow events)", self.language), expanded=False):
                log = _escape("\n".join(self.state.log[-40:])) or t("No events yet.", self.language)
                st.html(f'<div class="rai-log">{log}</div>')


def state_from_executions(executions: list[AgentExecutionRecord], include_academic: bool) -> ActivityState:
    """Rebuild final card states from stored telemetry (for history / results views)."""
    state = _initial_state(include_academic)
    for rec in sorted(executions, key=lambda r: (r.started_at or datetime.min, r.iteration)):
        card = state.cards.get(rec.agent_name)
        if card is None:
            continue
        card.runs += 1
        _apply_record(card, rec)
        state.iteration = max(state.iteration, rec.iteration)
    state.finished = True
    return state

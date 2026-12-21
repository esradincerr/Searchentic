"""Base agent class with prompt loading, sanitization, and execution telemetry."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import BASE_DIR
from models.research import AgentExecutionRecord, AgentName, AgentStatus
from providers.llm_provider import BaseLLMProvider

PROMPTS_DIR = BASE_DIR / "prompts"


class BaseAgent(ABC):
    """Shared foundation for all specialized Searchentic agents.

    The structure mirrors a PyTorch ``nn.Module`` from the course notebooks:

    * ``__init__`` sets up the agent's components (the LLM provider and any tools,
      e.g. a search client), like layers are created in ``Network.__init__``.
    * ``run(...)`` executes the agent's steps in a fixed order and returns a state
      update, like ``forward(x)`` passes a tensor through the layers in order.

    Each agent also has its own system prompt (``prompts/<name>.txt``), typed
    input arguments, a Pydantic output schema, and telemetry records.
    """

    agent_name: AgentName = AgentName.PLANNER
    prompt_filename: str = ""

    def __init__(self, llm_provider: BaseLLMProvider) -> None:
        self.llm = llm_provider
        self.logger = logging.getLogger(f"researchai.agents.{self.agent_name.value}")
        self._system_prompt_cache: str | None = None

    @abstractmethod
    def run(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Execute the agent's steps in order and return a ResearchState update (like forward())."""

    def load_system_prompt(self) -> str:
        """Load the agent's system prompt from prompts/<prompt_filename>."""
        if self._system_prompt_cache is not None:
            return self._system_prompt_cache
        if not self.prompt_filename:
            return ""
        path: Path = PROMPTS_DIR / self.prompt_filename
        if not path.exists():
            raise FileNotFoundError(f"Prompt file not found for {self.agent_name.value}: {path}")
        self._system_prompt_cache = path.read_text(encoding="utf-8").strip()
        return self._system_prompt_cache

    @staticmethod
    def start_execution(
        agent_name: AgentName,
        iteration: int,
        task_description: str,
    ) -> tuple[AgentExecutionRecord, datetime]:
        """Create an initial RUNNING telemetry record and return start timestamp."""
        now = datetime.now(timezone.utc)
        record = AgentExecutionRecord(
            agent_name=agent_name,
            iteration=iteration,
            status=AgentStatus.RUNNING,
            current_task=task_description,
            started_at=now,
        )
        return record, now

    @staticmethod
    def finish_execution(
        record: AgentExecutionRecord,
        started_at: datetime,
        status: AgentStatus = AgentStatus.COMPLETED,
        sources_collected: int = 0,
        tokens_used: int = 0,
        output_summary: str = "",
        error_message: str | None = None,
    ) -> AgentExecutionRecord:
        """Finalize an AgentExecutionRecord with elapsed duration and summary."""
        completed_at = datetime.now(timezone.utc)
        elapsed = max(0.0, (completed_at - started_at).total_seconds())
        return record.model_copy(
            update={
                "status": status,
                "duration_seconds": round(elapsed, 4),
                "sources_collected": sources_collected,
                "tokens_used": tokens_used,
                "output_summary": output_summary,
                "error_message": error_message,
                "completed_at": completed_at,
            }
        )

    @staticmethod
    def compute_usage_delta(
        llm_calls: int = 0,
        web_calls: int = 0,
        academic_calls: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
    ) -> dict[str, Any]:
        """Produce an additive usage dictionary compatible with ResearchState reducers."""
        return {
            "llm_calls": llm_calls,
            "web_search_calls": web_calls,
            "academic_search_calls": academic_calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }

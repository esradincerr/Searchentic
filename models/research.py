"""Core research workflow, planning, configuration, and execution tracking schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


class ResearchDepth(str, Enum):
    QUICK = "quick"
    STANDARD = "standard"
    DEEP = "deep"


class OutputLanguage(str, Enum):
    ENGLISH = "en"
    TURKISH = "tr"


class AgentName(str, Enum):
    PLANNER = "planner_agent"
    WEB_RESEARCH = "web_research_agent"
    ACADEMIC_RESEARCH = "academic_research_agent"
    ANALYSIS = "analysis_agent"
    CRITIC = "critic_agent"
    WRITER = "writer_agent"
    SINGLE_AGENT = "single_agent"


class AgentStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"


class ResearchConfig(BaseModel):
    """Runtime configuration for a single research session."""

    research_id: str = Field(default_factory=lambda: str(uuid4()))
    query: str = Field(..., min_length=3, max_length=2000)
    depth: ResearchDepth = ResearchDepth.STANDARD
    language: OutputLanguage = OutputLanguage.ENGLISH
    include_academic: bool = True
    include_openalex: bool = False
    llm_provider: Literal["gemini", "openai", "groq", "ollama", "mock"] = "gemini"
    llm_model: str = "gemini-3.5-flash"
    max_subtopics: int = Field(default=5, ge=1, le=20)
    max_web_queries: int = Field(default=5, ge=1, le=20)
    max_academic_queries: int = Field(default=3, ge=0, le=15)
    target_total_sources: int = Field(default=12, ge=1, le=100)
    max_retries: int = Field(default=2, ge=0, le=10)
    max_api_calls: int = Field(default=40, ge=5, le=500)
    max_tokens: int = Field(default=150_000, ge=5000, le=2_000_000)

    @field_validator("query")
    @classmethod
    def _clean_query(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("Research query must contain at least 3 non-whitespace characters.")
        return cleaned

    @property
    def source_cap(self) -> int:
        """Hard upper bound on sources across all iterations (initial pass + Critic refinements)."""
        return self.target_total_sources * 2 + 2

    def source_limit(self, iteration: int) -> int:
        """Sources an agent may hold after this iteration.

        The first pass aims for the target; each Critic refinement may add up to 4 more,
        never beyond ``source_cap``. Without this headroom a refinement could not add
        anything once the target was reached, so the Critic loop never had an effect.
        """
        return min(self.target_total_sources + 4 * max(0, iteration - 1), self.source_cap)


class ResearchPlan(BaseModel):
    """Structured output produced by the Planner Agent."""

    research_topic: str = Field(..., min_length=2)
    research_objective: str = Field(..., min_length=5)
    subtopics: list[str] = Field(..., min_length=1)
    web_search_queries: list[str] = Field(..., min_length=1)
    academic_search_queries: list[str] = Field(default_factory=list)
    research_priorities: list[str] = Field(default_factory=list)
    expected_sections: list[str] = Field(
        default_factory=lambda: [
            "Title",
            "Executive Summary",
            "Introduction",
            "Research Methodology",
            "Key Findings",
            "Detailed Analysis",
            "Comparative Analysis",
            "Advantages and Disadvantages",
            "Limitations and Research Gaps",
            "Conclusion",
            "References",
        ]
    )

    @field_validator("subtopics", "web_search_queries", mode="before")
    @classmethod
    def _strip_non_empty_list(cls, value: list[str]) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("Expected a list of strings.")
        cleaned = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        if not cleaned:
            raise ValueError("List must contain at least one non-empty item.")
        return cleaned


class AgentExecutionRecord(BaseModel):
    """Execution telemetry record for an agent step."""

    agent_name: AgentName
    iteration: int = Field(default=1, ge=1)
    status: AgentStatus = AgentStatus.PENDING
    current_task: str = ""
    duration_seconds: float = Field(default=0.0, ge=0.0)
    sources_collected: int = Field(default=0, ge=0)
    tokens_used: int = Field(default=0, ge=0)
    output_summary: str = ""
    error_message: str | None = None
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None


class ApiUsageStats(BaseModel):
    """Accumulated API and token usage across a research run."""

    llm_calls: int = Field(default=0, ge=0)
    web_search_calls: int = Field(default=0, ge=0)
    academic_search_calls: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0.0)

    @property
    def total_api_calls(self) -> int:
        return self.llm_calls + self.web_search_calls + self.academic_search_calls

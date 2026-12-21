"""Planner Agent: decomposes a user query into a structured ResearchPlan."""

from __future__ import annotations

from typing import Any

from agents.base_agent import BaseAgent
from agents.language import language_rule
from config import SUPPORTED_LANGUAGES
from models.research import AgentName, AgentStatus, ResearchConfig, ResearchPlan


class PlannerAgent(BaseAgent):
    """Generates a validated ResearchPlan bounded by the configured research mode."""

    agent_name = AgentName.PLANNER
    prompt_filename = "planner.txt"

    def run(self, config: ResearchConfig, iteration: int = 1) -> dict[str, Any]:
        """Execute planning for the given ResearchConfig and return state updates."""
        # Step 1: mark the agent as running (telemetry shown in the UI)
        exec_record, started_at = self.start_execution(
            self.agent_name,
            iteration=iteration,
            task_description=f"Planning research strategy for '{config.query[:80]}'",
        )
        system_prompt = self.load_system_prompt()
        language_label = SUPPORTED_LANGUAGES.get(config.language.value, "English")

        # Step 2: build the prompt from the research question and mode limits
        prompt = (
            f"Research Question: {config.query}\n"
            f"Research Depth: {config.depth.value}\n"
            f"Target Report Language: {language_label} ({config.language.value})\n"
            f"Academic Search Enabled: {config.include_academic}\n"
            f"Constraints:\n"
            f"- Maximum subtopics: {config.max_subtopics}\n"
            f"- Maximum web search queries: {config.max_web_queries}\n"
            f"- Maximum academic search queries: {config.max_academic_queries if config.include_academic else 0}\n\n"
            "Generate a focused, non-redundant ResearchPlan."
            + language_rule(config)
        )

        try:
            # Step 3: ask the LLM for a structured plan (parsed and validated by Pydantic)
            plan, llm_resp = self.llm.generate_structured(
                prompt=prompt,
                schema=ResearchPlan,
                system_prompt=system_prompt,
            )

            # Step 4: enforce the configured budget caps deterministically
            bounded_academic = (
                plan.academic_search_queries[: config.max_academic_queries]
                if config.include_academic and config.max_academic_queries > 0
                else []
            )
            bounded_plan = plan.model_copy(
                update={
                    "subtopics": plan.subtopics[: config.max_subtopics],
                    "web_search_queries": plan.web_search_queries[: config.max_web_queries],
                    "academic_search_queries": bounded_academic,
                }
            )

            # Step 5: finish telemetry and return the state update for LangGraph
            finished = self.finish_execution(
                exec_record,
                started_at=started_at,
                status=AgentStatus.COMPLETED,
                tokens_used=llm_resp.total_tokens,
                output_summary=(
                    f"Planned {len(bounded_plan.subtopics)} subtopics, "
                    f"{len(bounded_plan.web_search_queries)} web queries, and "
                    f"{len(bounded_plan.academic_search_queries)} academic queries."
                ),
            )
            return {
                "research_objective": bounded_plan.research_objective,
                "subtopics": bounded_plan.subtopics,
                "web_search_queries": bounded_plan.web_search_queries,
                "academic_search_queries": bounded_plan.academic_search_queries,
                "research_plan": bounded_plan,
                "agent_executions": [finished],
                "api_usage": self.compute_usage_delta(
                    llm_calls=1,
                    prompt_tokens=llm_resp.prompt_tokens,
                    completion_tokens=llm_resp.completion_tokens,
                    total_tokens=llm_resp.total_tokens,
                ),
            }
        except Exception as exc:
            self.logger.exception("PlannerAgent failed: %s", exc)
            finished = self.finish_execution(
                exec_record,
                started_at=started_at,
                status=AgentStatus.FAILED,
                output_summary="Planning failed.",
                error_message=str(exc),
            )
            return {
                "agent_executions": [finished],
                "error_logs": [f"PlannerAgent error: {exc}"],
            }

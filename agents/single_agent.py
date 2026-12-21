"""Single-agent research baseline (System A) for the academic evaluation.

One agent with one system prompt plans, searches and writes. It uses exactly the
same LLM provider, search tools, SourceRegistry, CitationValidator and budget
limits as the six-agent workflow (System B), but has no specialist roles, no
parallel branches, no separate analysis step and no Critic-driven refinement.
That difference is what the benchmark measures.
"""

from __future__ import annotations

from typing import Any

from agents.base_agent import BaseAgent
from agents.language import language_rule
from agents.writer_agent import WriterAgent, _WriterDraft
from config import SUPPORTED_LANGUAGES
from models.report import ResearchReport
from models.research import AgentName, AgentStatus, ResearchConfig, ResearchPlan
from models.source import AcademicPublicationRecord
from providers.llm_provider import BaseLLMProvider
from tools.academic_search import BaseAcademicSearchClient
from tools.citation_validator import CitationValidator
from tools.source_registry import SourceRegistry
from tools.web_search import BaseWebSearchClient, WebSearchConfigurationError, wrap_untrusted_content


class SingleResearchAgent(BaseAgent):
    """Plans, searches and writes the full report alone (no Critic loop)."""

    agent_name = AgentName.SINGLE_AGENT
    prompt_filename = "single_agent.txt"

    def __init__(
        self,
        llm_provider: BaseLLMProvider,
        web_search_client: BaseWebSearchClient,
        academic_search_client: BaseAcademicSearchClient,
    ) -> None:
        super().__init__(llm_provider=llm_provider)
        self.web_search_client = web_search_client
        self.academic_search_client = academic_search_client
        self.validator = CitationValidator()

    def run(self, config: ResearchConfig) -> dict[str, Any]:
        """Run plan -> search -> write sequentially and return a ResearchState update."""
        # Step 1: mark the agent as running
        exec_record, started_at = self.start_execution(
            self.agent_name, iteration=1, task_description=f"Researching '{config.query[:80]}' alone"
        )
        system_prompt = self.load_system_prompt()
        usage = self.compute_usage_delta()
        errors: list[str] = []
        api_calls = 0

        def add_llm_usage(response: Any) -> None:
            nonlocal api_calls
            api_calls += 1
            usage["llm_calls"] += 1
            usage["prompt_tokens"] += response.prompt_tokens
            usage["completion_tokens"] += response.completion_tokens
            usage["total_tokens"] += response.total_tokens

        try:
            # Step 2: plan subtopics and search queries (same schema and limits as the Planner)
            plan_prompt = (
                f"Research Question: {config.query}\n"
                f"Research Depth: {config.depth.value}\n"
                f"Constraints:\n- Maximum subtopics: {config.max_subtopics}\n"
                f"- Maximum web search queries: {config.max_web_queries}\n"
                f"- Maximum academic search queries: {config.max_academic_queries if config.include_academic else 0}\n\n"
                "Generate a focused, non-redundant ResearchPlan."
                + language_rule(config)
            )
            plan, response = self.llm.generate_structured(plan_prompt, ResearchPlan, system_prompt)
            add_llm_usage(response)
            plan = plan.model_copy(
                update={
                    "subtopics": plan.subtopics[: config.max_subtopics],
                    "web_search_queries": plan.web_search_queries[: config.max_web_queries],
                    "academic_search_queries": (
                        plan.academic_search_queries[: config.max_academic_queries] if config.include_academic else []
                    ),
                }
            )

            # Step 3: run the search tools sequentially and register unique sources
            registry = SourceRegistry()
            per_query = max(2, min(5, config.target_total_sources))
            search_depth = "advanced" if config.depth.value == "deep" else "basic"
            for query in plan.web_search_queries:
                if registry.total_sources() >= config.target_total_sources or api_calls + 2 > config.max_api_calls:
                    break
                try:
                    api_calls += 1
                    usage["web_search_calls"] += 1
                    hits = self.web_search_client.search(query=query, max_results=per_query, search_depth=search_depth)
                except WebSearchConfigurationError as exc:
                    errors.append(str(exc))
                    break
                except Exception as exc:
                    errors.append(f"Web search failed for '{query}': {exc}")
                    continue
                for hit in hits:
                    if registry.total_sources() >= config.target_total_sources:
                        break
                    record, added = registry.register_web_source(
                        title=hit.title, url=hit.url, retrieved_content=hit.content,
                        relevant_evidence=hit.content[:400].strip(), relevance_score=hit.score,
                        author=hit.author, published_date=hit.published_date, source_type=hit.source_type,
                    )
                    if added and record.relevant_evidence:
                        registry.register_evidence(record.source_id, "search result", record.relevant_evidence)

            for query in plan.academic_search_queries:
                if registry.total_sources() >= config.target_total_sources or api_calls + 2 > config.max_api_calls:
                    break
                try:
                    api_calls += 1
                    usage["academic_search_calls"] += 1
                    papers = self.academic_search_client.search(query=query, max_results=per_query)
                except Exception as exc:
                    errors.append(f"Academic search failed for '{query}': {exc}")
                    continue
                for paper in papers:
                    if registry.total_sources() >= config.target_total_sources:
                        break
                    record, added = registry.register_academic_source(
                        paper_title=paper.paper_title, paper_url=paper.paper_url, authors=paper.authors,
                        publication_year=paper.publication_year, abstract=paper.abstract, doi=paper.doi,
                        pdf_url=paper.pdf_url, access_level=paper.access_level, provider=paper.provider,
                        venue=paper.venue, is_preprint=paper.is_preprint, relevance_score=paper.relevance_score,
                    )
                    if added and record.abstract:
                        registry.register_evidence(
                            record.source_id, "abstract", record.abstract[:400], relevance_note="Abstract only."
                        )

            # Step 4: write the report in one LLM call from the numbered source registry
            bibliography = registry.to_bibliography()
            blocks = []
            for entry in bibliography:
                source = registry.get_source(entry.source_id)
                if isinstance(source, AcademicPublicationRecord):
                    body = f"[Access: {source.access_level.value}, Preprint: {source.is_preprint}] {source.abstract}"
                else:
                    body = source.retrieved_content if source is not None else ""
                blocks.append(
                    f"Citation [{entry.citation_number}] -> {entry.source_id}:\n"
                    + wrap_untrusted_content(entry.source_id, entry.title, entry.url, body)
                )
            write_prompt = (
                f"Research Question: {config.query}\n"
                f"Subtopics: {plan.subtopics}\n"
                f"Target Language: {SUPPORTED_LANGUAGES.get(config.language.value, 'English')} ({config.language.value})\n"
                f"Expected Sections: {plan.expected_sections}\n\n"
                "Verified Source Registry (use ONLY these [n] citation numbers):\n"
                + ("\n\n".join(blocks) if blocks else "(no sources were retrieved)")
                + "\n\nWrite a comprehensive, balanced report using inline [n] citations."
                + language_rule(config)
            )
            draft, response = self.llm.generate_structured(write_prompt, _WriterDraft, system_prompt)
            add_llm_usage(response)

            # Step 5: deterministic citation validation (identical to the Writer Agent)
            draft = draft.model_copy(
                update={"sections": WriterAgent.attach_cited_sources(draft.sections, bibliography)}
            )
            markdown = WriterAgent._format_markdown(
                title=draft.title, executive_summary=draft.executive_summary, sections=draft.sections,
                limitations=draft.limitations, bibliography=bibliography, language=config.language,
            )
            report = ResearchReport(
                research_id=config.research_id, title=draft.title, executive_summary=draft.executive_summary,
                sections=draft.sections, key_findings=draft.key_findings,
                contradictory_findings=draft.contradictory_findings, limitations=draft.limitations,
                bibliography=bibliography, markdown_content=markdown, language=config.language,
            )
            report = report.model_copy(
                update={"citation_validation": self.validator.validate_report(report, registry, registry.evidence)}
            )

            # Step 6: finish telemetry and return the state update
            finished = self.finish_execution(
                exec_record, started_at, status=AgentStatus.COMPLETED,
                sources_collected=registry.total_sources(), tokens_used=usage["total_tokens"],
                output_summary=(
                    f"Planned {len(plan.subtopics)} subtopics, collected {registry.total_sources()} source(s), "
                    f"wrote report with citations_valid={report.citation_validation.is_valid}."
                ),
            )
            return {
                "research_objective": plan.research_objective,
                "subtopics": plan.subtopics,
                "web_search_queries": plan.web_search_queries,
                "academic_search_queries": plan.academic_search_queries,
                "research_plan": plan,
                "web_sources": registry.web_sources,
                "academic_sources": registry.academic_sources,
                "extracted_evidence": registry.evidence,
                "final_report": report,
                "agent_executions": [finished],
                "api_usage": usage,
                "error_logs": errors,
            }
        except Exception as exc:
            self.logger.exception("SingleResearchAgent failed: %s", exc)
            finished = self.finish_execution(
                exec_record, started_at, status=AgentStatus.FAILED,
                output_summary="Single-agent research failed.", error_message=str(exc),
            )
            return {
                "agent_executions": [finished],
                "api_usage": usage,
                "error_logs": [*errors, f"SingleResearchAgent error: {exc}"],
            }

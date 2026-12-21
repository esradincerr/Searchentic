"""Web Research Agent: executes Tavily/mock searches and extracts grounded evidence."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from agents.base_agent import BaseAgent
from agents.language import language_rule
from models.evidence import EvidenceRecord
from models.research import AgentName, AgentStatus, ResearchConfig
from models.source import SourceRecord
from providers.llm_provider import BaseLLMProvider
from tools.source_registry import SourceRegistry
from agents.relevance import EXTRACTION_BATCH_SIZE, RELEVANCE_INSTRUCTIONS, exclusion_note, is_off_topic
from tools.web_search import (
    BaseWebSearchClient,
    WebSearchConfigurationError,
    wrap_untrusted_content,
)


class _ExtractedSourceInsight(BaseModel):
    source_id: str
    subtopic: str
    relevant_evidence: str
    relevance_score: float = Field(default=0.7, ge=0.0, le=1.0)
    is_relevant: bool = True


class _WebEvidenceBatch(BaseModel):
    insights: list[_ExtractedSourceInsight] = Field(default_factory=list)


class WebResearchAgent(BaseAgent):
    """Retrieves real web sources, deduplicates them, and records evidence excerpts."""

    agent_name = AgentName.WEB_RESEARCH
    prompt_filename = "web_researcher.txt"

    def __init__(
        self,
        llm_provider: BaseLLMProvider,
        search_client: BaseWebSearchClient,
    ) -> None:
        super().__init__(llm_provider=llm_provider)
        self.search_client = search_client

    def run(
        self,
        config: ResearchConfig,
        queries: list[str],
        subtopics: list[str],
        existing_web_sources: list[SourceRecord] | None = None,
        iteration: int = 1,
        current_api_calls: int = 0,
    ) -> dict[str, Any]:
        """Run web search queries, register unique sources, and extract evidence."""
        # Step 1: mark the agent as running
        exec_record, started_at = self.start_execution(
            self.agent_name,
            iteration=iteration,
            task_description=f"Executing {len(queries)} web search queries (iteration {iteration})",
        )

        if not queries:
            finished = self.finish_execution(
                exec_record,
                started_at=started_at,
                status=AgentStatus.SKIPPED,
                output_summary="No web search queries provided.",
            )
            return {"agent_executions": [finished]}

        # Step 2: rebuild the source registry so IDs and duplicates stay consistent across iterations
        registry = SourceRegistry.from_records(web_sources=existing_web_sources or [])
        newly_added_sources: list[SourceRecord] = []
        new_evidence: list[EvidenceRecord] = []
        errors: list[str] = []
        web_calls = 0
        llm_calls = 0
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0

        search_depth = "advanced" if config.depth.value == "deep" else "basic"
        per_query_results = max(2, min(5, config.target_total_sources))

        # Step 3: run each search query and register unique sources (dedupe by normalized URL)
        for query in queries:
            if registry.total_sources() >= config.source_limit(iteration):
                break
            if current_api_calls + web_calls >= config.max_api_calls:
                errors.append("API call budget reached during web research.")
                break

            try:
                web_calls += 1
                raw_hits = self.search_client.search(
                    query=query,
                    max_results=per_query_results,
                    search_depth=search_depth,
                )
            except WebSearchConfigurationError as cfg_err:
                errors.append(str(cfg_err))
                break
            except Exception as exc:
                self.logger.warning("Web search failed for query %r: %s", query, exc)
                errors.append(f"Web search failed for '{query}': {exc}")
                continue

            for hit in raw_hits:
                if registry.total_sources() >= config.source_limit(iteration):
                    break
                # Keep original metadata strictly intact without fabricating missing fields
                record, added = registry.register_web_source(
                    title=hit.title,
                    url=hit.url,
                    retrieved_content=hit.content,
                    relevant_evidence=hit.content[:400].strip(),
                    relevance_score=hit.score,
                    author=hit.author,
                    published_date=hit.published_date,
                    source_type=hit.source_type,
                )
                if added:
                    newly_added_sources.append(record)

        # Refine evidence extraction using LLM over sanitized untrusted blocks when sources exist
        excluded_titles: list[str] = []
        # Step 4: the extraction LLM reads the new sources in batches of 10, so every source gets
        # its evidence written in the report language. Without it, the raw snippet is kept.
        insights_by_id: dict[str, Any] = {}
        subtopic_list = ", ".join(subtopics) if subtopics else config.query
        for start in range(0, len(newly_added_sources), EXTRACTION_BATCH_SIZE):
            if current_api_calls + web_calls + llm_calls + 1 > config.max_api_calls:
                break
            batch_sources = newly_added_sources[start : start + EXTRACTION_BATCH_SIZE]
            wrapped_blocks = [
                wrap_untrusted_content(
                    source_id=src.source_id,
                    title=src.title,
                    url=src.url,
                    content=src.retrieved_content,
                )
                for src in batch_sources
            ]
            # ask the LLM to extract evidence from the retrieved (untrusted) content
            extraction_prompt = (
                f"Research Question: {config.query}\n"
                f"Subtopics: {subtopic_list}\n\n"
                "Extract concise factual evidence and assign each source to the most relevant subtopic.\n"
                "Use ONLY the source_ids listed below.\n"
                + RELEVANCE_INSTRUCTIONS
                + "\n"
                + "\n\n".join(wrapped_blocks)
                + language_rule(config)
            )
            try:
                batch, llm_resp = self.llm.generate_structured(
                    prompt=extraction_prompt,
                    schema=_WebEvidenceBatch,
                    system_prompt=self.load_system_prompt(),
                )
            except Exception as exc:
                self.logger.warning("LLM evidence extraction failed, keeping raw snippets: %s", exc)
                break
            llm_calls += 1
            prompt_tokens += llm_resp.prompt_tokens
            completion_tokens += llm_resp.completion_tokens
            total_tokens += llm_resp.total_tokens
            insights_by_id.update({ins.source_id: ins for ins in batch.insights})

        updated_sources: list[SourceRecord] = []
        for src in newly_added_sources:
            insight = insights_by_id.get(src.source_id)
            if insight and is_off_topic(insight):
                excluded_titles.append(src.title)
                continue
            if insight and insight.relevant_evidence.strip():
                updated = src.model_copy(
                    update={
                        "relevant_evidence": insight.relevant_evidence.strip(),
                        "relevance_score": insight.relevance_score,
                    }
                )
                updated_sources.append(updated)
                ev = registry.register_evidence(
                    source_id=src.source_id,
                    subtopic=insight.subtopic or (subtopics[0] if subtopics else config.query),
                    excerpt=insight.relevant_evidence.strip(),
                    relevance_note="Extracted by WebResearchAgent",
                    confidence=insight.relevance_score,
                )
                new_evidence.append(ev)
            else:
                updated_sources.append(src)
                if src.relevant_evidence:
                    new_evidence.append(
                        registry.register_evidence(
                            source_id=src.source_id,
                            subtopic=subtopics[0] if subtopics else config.query,
                            excerpt=src.relevant_evidence,
                            relevance_note="Snippet fallback",
                            confidence=src.relevance_score,
                        )
                    )
        newly_added_sources = updated_sources

        status = (
            AgentStatus.FAILED
            if errors and not newly_added_sources and web_calls == 0
            else AgentStatus.COMPLETED
        )
        # Step 5: finish telemetry and return only the new state updates
        finished = self.finish_execution(
            exec_record,
            started_at=started_at,
            status=status,
            sources_collected=len(newly_added_sources),
            tokens_used=total_tokens,
            output_summary=(
                f"Executed {web_calls} web search call(s) and registered "
                f"{len(newly_added_sources)} unique source(s)."
                + exclusion_note(excluded_titles)
            ),
            error_message="; ".join(errors) if errors else None,
        )

        return {
            "web_sources": newly_added_sources,
            "extracted_evidence": new_evidence,
            "agent_executions": [finished],
            "error_logs": errors,
            "api_usage": self.compute_usage_delta(
                llm_calls=llm_calls,
                web_calls=web_calls,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
        }

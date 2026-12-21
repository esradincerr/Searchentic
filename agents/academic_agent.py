"""Academic Research Agent: searches arXiv/OpenAlex and extracts abstract-level findings."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from agents.base_agent import BaseAgent
from agents.language import language_rule
from models.evidence import EvidenceRecord
from models.research import AgentName, AgentStatus, ResearchConfig
from models.source import AcademicPublicationRecord
from providers.llm_provider import BaseLLMProvider
from tools.academic_search import BaseAcademicSearchClient, CompositeAcademicSearchClient
from tools.source_registry import SourceRegistry
from agents.relevance import EXTRACTION_BATCH_SIZE, RELEVANCE_INSTRUCTIONS, exclusion_note, is_off_topic
from tools.web_search import wrap_untrusted_content


class _ExtractedAcademicInsight(BaseModel):
    source_id: str
    subtopic: str
    relevant_findings: str
    relevance_score: float = Field(default=0.75, ge=0.0, le=1.0)
    is_relevant: bool = True


class _AcademicEvidenceBatch(BaseModel):
    insights: list[_ExtractedAcademicInsight] = Field(default_factory=list)


class AcademicResearchAgent(BaseAgent):
    """Retrieves academic publications via arXiv / OpenAlex without overstating access level."""

    agent_name = AgentName.ACADEMIC_RESEARCH
    prompt_filename = "academic_researcher.txt"

    def __init__(
        self,
        llm_provider: BaseLLMProvider,
        academic_client: BaseAcademicSearchClient,
    ) -> None:
        super().__init__(llm_provider=llm_provider)
        self.academic_client = academic_client

    def run(
        self,
        config: ResearchConfig,
        queries: list[str],
        subtopics: list[str],
        existing_academic_sources: list[AcademicPublicationRecord] | None = None,
        iteration: int = 1,
        current_api_calls: int = 0,
    ) -> dict[str, Any]:
        """Execute academic searches, register deduplicated papers, and extract findings."""
        # Step 1: mark the agent as running
        exec_record, started_at = self.start_execution(
            self.agent_name,
            iteration=iteration,
            task_description=f"Executing {len(queries)} academic search queries (iteration {iteration})",
        )

        if not config.include_academic or not queries:
            finished = self.finish_execution(
                exec_record,
                started_at=started_at,
                status=AgentStatus.SKIPPED,
                output_summary="Academic research disabled or no academic queries provided.",
            )
            return {"agent_executions": [finished]}

        # Step 2: rebuild the registry of previously collected publications
        registry = SourceRegistry.from_records(academic_sources=existing_academic_sources or [])
        newly_added_papers: list[AcademicPublicationRecord] = []
        new_evidence: list[EvidenceRecord] = []
        errors: list[str] = []
        academic_calls = 0
        llm_calls = 0
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0

        per_query_results = max(2, min(5, config.target_total_sources))

        # Step 3: search arXiv/OpenAlex and register unique publications (dedupe by DOI/title)
        for query in queries:
            if len(registry.academic_sources) >= max(2, config.target_total_sources // 2 + 2) + 2 * (iteration - 1):
                break
            if current_api_calls + academic_calls >= config.max_api_calls:
                errors.append("API call budget reached during academic research.")
                break

            try:
                academic_calls += 1
                raw_hits = self.academic_client.search(query=query, max_results=per_query_results)
                if isinstance(self.academic_client, CompositeAcademicSearchClient):
                    errors.extend(self.academic_client.partial_errors)
            except Exception as exc:
                self.logger.warning("Academic search failed for query %r: %s", query, exc)
                errors.append(f"Academic search failed for '{query}': {exc}")
                continue

            for hit in raw_hits:
                record, added = registry.register_academic_source(
                    paper_title=hit.paper_title,
                    paper_url=hit.paper_url,
                    authors=hit.authors,
                    publication_year=hit.publication_year,
                    abstract=hit.abstract,
                    doi=hit.doi,
                    pdf_url=hit.pdf_url,
                    relevant_findings=hit.abstract[:450].strip(),
                    access_level=hit.access_level,
                    provider=hit.provider,
                    venue=hit.venue,
                    is_preprint=hit.is_preprint,
                    relevance_score=hit.relevance_score,
                )
                if added:
                    newly_added_papers.append(record)

        excluded_titles: list[str] = []
        # Step 4: the extraction LLM reads the new sources in batches of 10, so every source gets
        # its evidence written in the report language. Without it, the raw snippet is kept.
        insights_by_id: dict[str, Any] = {}
        subtopic_list = ", ".join(subtopics) if subtopics else config.query
        for start in range(0, len(newly_added_papers), EXTRACTION_BATCH_SIZE):
            if current_api_calls + academic_calls + llm_calls + 1 > config.max_api_calls:
                break
            batch_sources = newly_added_papers[start : start + EXTRACTION_BATCH_SIZE]
            wrapped_blocks = [
                wrap_untrusted_content(
                    source_id=paper.source_id,
                    title=paper.paper_title,
                    url=paper.paper_url,
                    content=(
                        f"Access Level: {paper.access_level.value} | "
                        f"Preprint: {paper.is_preprint} | "
                        f"Year: {paper.publication_year or 'unknown'}\n"
                        f"Abstract: {paper.abstract}"
                    ),
                )
                for paper in batch_sources
            ]
            # extract findings from abstracts only (never claim full-text analysis)
            extraction_prompt = (
                f"Research Question: {config.query}\n"
                f"Subtopics: {subtopic_list}\n\n"
                "Extract key scientific findings and limitations strictly from the abstracts below.\n"
                "Note whether each paper is a preprint and remember access_level is abstract-only.\n"
                + RELEVANCE_INSTRUCTIONS
                + "\n"
                + "\n\n".join(wrapped_blocks)
                + language_rule(config)
            )
            try:
                batch, llm_resp = self.llm.generate_structured(
                    prompt=extraction_prompt,
                    schema=_AcademicEvidenceBatch,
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

        updated_papers: list[AcademicPublicationRecord] = []
        for paper in newly_added_papers:
            ins = insights_by_id.get(paper.source_id)
            if ins and is_off_topic(ins):
                excluded_titles.append(paper.paper_title)
                continue
            if ins and ins.relevant_findings.strip():
                updated = paper.model_copy(
                    update={
                        "relevant_findings": ins.relevant_findings.strip(),
                        "relevance_score": ins.relevance_score,
                    }
                )
                updated_papers.append(updated)
                new_evidence.append(
                    registry.register_evidence(
                        source_id=paper.source_id,
                        subtopic=ins.subtopic or (subtopics[0] if subtopics else config.query),
                        excerpt=ins.relevant_findings.strip(),
                        relevance_note=f"Academic ({paper.access_level.value})",
                        confidence=ins.relevance_score,
                    )
                )
            else:
                updated_papers.append(paper)
                if paper.relevant_findings:
                    new_evidence.append(
                        registry.register_evidence(
                            source_id=paper.source_id,
                            subtopic=subtopics[0] if subtopics else config.query,
                            excerpt=paper.relevant_findings,
                            relevance_note=f"Abstract fallback ({paper.access_level.value})",
                            confidence=paper.relevance_score,
                        )
                    )
        newly_added_papers = updated_papers

        status = (
            AgentStatus.FAILED
            if errors and not newly_added_papers and academic_calls == 0
            else AgentStatus.COMPLETED
        )
        # Step 5: finish telemetry and return only the new state updates
        finished = self.finish_execution(
            exec_record,
            started_at=started_at,
            status=status,
            sources_collected=len(newly_added_papers),
            tokens_used=total_tokens,
            output_summary=(
                f"Executed {academic_calls} academic search call(s) and registered "
                f"{len(newly_added_papers)} unique publication(s)."
                + exclusion_note(excluded_titles)
            ),
            error_message="; ".join(errors) if errors else None,
        )
        return {
            "academic_sources": newly_added_papers,
            "extracted_evidence": new_evidence,
            "agent_executions": [finished],
            "error_logs": errors,
            "api_usage": self.compute_usage_delta(
                llm_calls=llm_calls,
                academic_calls=academic_calls,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
        }

"""Critic Agent: evaluates coverage, grounding, diversity, and triggers refinement loops."""

from __future__ import annotations

from typing import Any

from agents.base_agent import BaseAgent
from agents.language import language_rule
from models.evidence import AnalysisResult, CriticFeedback, EvidenceRecord
from models.research import AgentName, AgentStatus, ResearchConfig
from models.source import AcademicPublicationRecord, SourceRecord
from providers.llm_provider import BaseLLMProvider
from tools.source_validator import SourceValidator


class CriticAgent(BaseAgent):
    """Audits research sufficiency and decides whether targeted follow-up research is needed."""

    agent_name = AgentName.CRITIC
    prompt_filename = "critic.txt"

    def __init__(self, llm_provider: BaseLLMProvider) -> None:
        super().__init__(llm_provider=llm_provider)
        self.source_validator = SourceValidator()

    def run(
        self,
        config: ResearchConfig,
        subtopics: list[str],
        web_sources: list[SourceRecord],
        academic_sources: list[AcademicPublicationRecord],
        evidence: list[EvidenceRecord],
        analysis: AnalysisResult | None,
        retry_count: int = 0,
        iteration: int = 1,
        current_api_calls: int = 0,
        current_total_tokens: int = 0,
    ) -> dict[str, Any]:
        """Evaluate current research completeness and decide whether to refine or write."""
        # Step 1: mark the agent as running
        exec_record, started_at = self.start_execution(
            self.agent_name,
            iteration=iteration,
            task_description=f"Evaluating research sufficiency (iteration {iteration}, retry {retry_count}/{config.max_retries})",
        )

        # Step 2: deterministic checks first (duplicates, metadata, TF-IDF coverage)
        validation = self.source_validator.validate(
            web_sources=web_sources,
            academic_sources=academic_sources,
            evidence_records=evidence,
            analysis=analysis,
            subtopics=subtopics,
        )

        retries_remaining = max(0, config.max_retries - retry_count)
        budget_remaining = (
            current_api_calls + 2 <= config.max_api_calls
            and current_total_tokens < config.max_tokens
            and validation.total_sources < config.source_cap
        )

        analysis_dump = analysis.model_dump() if analysis else {"overall_synthesis": "No analysis available."}
        # Step 3: build the prompt with the deterministic findings and retry budget
        prompt = (
            f"Research Question: {config.query}\n"
            f"Planned Subtopics: {subtopics}\n"
            f"Current Retry Count: {retry_count} / {config.max_retries} (retries remaining: {retries_remaining})\n"
            f"Source Budget: {validation.total_sources} / {config.target_total_sources}\n"
            f"Deterministic Validation Summary:\n"
            f"- Web sources: {validation.web_source_count}\n"
            f"- Academic sources: {validation.academic_source_count}\n"
            f"- Unique domains: {validation.unique_domain_count}\n"
            f"- Unlinked claims: {validation.unlinked_claims}\n"
            f"- Unregistered claim source IDs: {validation.unregistered_claim_source_ids}\n"
            f"- Metadata warnings: {validation.missing_metadata_warnings[:5]}\n"
            f"- Near-duplicate sources (TF-IDF cosine >= 0.9): {validation.near_duplicate_sources[:5]}\n"
            f"- Lexical subtopic coverage (TF-IDF cosine, word overlap only): {validation.subtopic_coverage}\n"
            f"- Subtopics with no lexical match in evidence: {validation.lexically_uncovered_subtopics}\n\n"
            f"Analysis Summary:\n{analysis_dump}\n\n"
            "Evaluate research quality and return a CriticFeedback assessment."
            + language_rule(config)
        )

        try:
            # Step 4: ask the LLM for a heuristic quality assessment
            feedback, llm_resp = self.llm.generate_structured(
                prompt=prompt,
                schema=CriticFeedback,
                system_prompt=self.load_system_prompt(),
            )

            # Enforce deterministic guardrails: never exceed retry/budget limits or fabricate approval
            can_refine = retries_remaining > 0 and budget_remaining
            has_queries = bool(feedback.additional_web_queries or feedback.additional_academic_queries)

            # If deterministic checks found zero sources or unlinked claims and retries remain, ensure refinement triggers
            wants_more = feedback.requires_additional_research or (
                not feedback.approved and has_queries
            )
            if validation.total_sources == 0 and can_refine:
                wants_more = True
                if not feedback.additional_web_queries:
                    feedback = feedback.model_copy(
                        update={"additional_web_queries": [f"{config.query} overview research"]}
                    )

            final_requires_more = bool(wants_more and can_refine and (feedback.additional_web_queries or feedback.additional_academic_queries))
            final_approved = bool(feedback.approved and not final_requires_more and validation.total_sources > 0)

            rationale = feedback.rationale
            if wants_more and not can_refine:
                rationale = (
                    f"{rationale} [Stopped refinement: retry or resource budget reached "
                    f"({retry_count}/{config.max_retries}). Proceeding with available evidence.]"
                ).strip()

            normalized_feedback = feedback.model_copy(
                update={
                    "approved": final_approved,
                    "requires_additional_research": final_requires_more,
                    "is_heuristic": True,
                    "rationale": rationale,
                    "additional_web_queries": feedback.additional_web_queries[:3] if final_requires_more else [],
                    "additional_academic_queries": (
                        feedback.additional_academic_queries[:2]
                        if (final_requires_more and config.include_academic)
                        else []
                    ),
                }
            )

            next_retry = retry_count + 1 if final_requires_more else retry_count
            next_iteration = iteration + 1 if final_requires_more else iteration

            # Step 5: finish telemetry and decide: refine (new queries) or write
            finished = self.finish_execution(
                exec_record,
                started_at=started_at,
                status=AgentStatus.COMPLETED,
                tokens_used=llm_resp.total_tokens,
                output_summary=(
                    f"Heuristic score={normalized_feedback.overall_quality_score:.1f}/100, "
                    f"approved={normalized_feedback.approved}, "
                    f"refine={normalized_feedback.requires_additional_research}."
                ),
            )

            quality_snapshot = {
                "overall_quality_score": normalized_feedback.overall_quality_score,
                "topic_coverage_score": normalized_feedback.topic_coverage_score,
                "evidence_support_score": normalized_feedback.evidence_support_score,
                "source_diversity_score": normalized_feedback.source_diversity_score,
                "is_heuristic": True,
                "deterministic_source_valid": validation.is_valid,
            }

            result: dict[str, Any] = {
                "critic_feedback": normalized_feedback,
                "quality_assessment": quality_snapshot,
                "approved": normalized_feedback.approved,
                "retry_count": next_retry,
                "iteration": next_iteration,
                "agent_executions": [finished],
                "api_usage": self.compute_usage_delta(
                    llm_calls=1,
                    prompt_tokens=llm_resp.prompt_tokens,
                    completion_tokens=llm_resp.completion_tokens,
                    total_tokens=llm_resp.total_tokens,
                ),
            }
            if final_requires_more:
                result["web_search_queries"] = normalized_feedback.additional_web_queries
                result["academic_search_queries"] = normalized_feedback.additional_academic_queries
            return result
        except Exception as exc:
            self.logger.exception("CriticAgent failed: %s", exc)
            fallback_feedback = CriticFeedback(
                approved=False,
                overall_quality_score=50.0,
                topic_coverage_score=50.0,
                evidence_support_score=50.0,
                source_diversity_score=50.0,
                recommended_improvements=["Critic evaluation encountered an error; inspect report limitations."],
                requires_additional_research=False,
                is_heuristic=True,
                rationale=f"CriticAgent error fallback: {exc}",
            )
            finished = self.finish_execution(
                exec_record,
                started_at=started_at,
                status=AgentStatus.FAILED,
                output_summary="Critic evaluation failed; routing to writer with fallback warning.",
                error_message=str(exc),
            )
            return {
                "critic_feedback": fallback_feedback,
                "approved": False,
                "agent_executions": [finished],
                "error_logs": [f"CriticAgent error: {exc}"],
            }

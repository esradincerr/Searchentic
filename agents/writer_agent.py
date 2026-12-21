"""Writer Agent: generates source-grounded research reports with validated [n] citations."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from agents.base_agent import BaseAgent
from agents.language import language_rule
from config import SUPPORTED_LANGUAGES
from models.evidence import AnalysisResult, CriticFeedback, EvidenceRecord
from models.report import BibliographyEntry, ReportSection, ResearchReport
from models.research import AgentName, AgentStatus, OutputLanguage, ResearchConfig, ResearchPlan
from models.source import AcademicPublicationRecord, SourceRecord
from tools.citation_validator import CitationValidator, extract_inline_citation_numbers
from tools.localization import localize_heading, t
from tools.source_registry import SourceRegistry
from tools.web_search import wrap_untrusted_content


class _WriterDraft(BaseModel):
    title: str
    executive_summary: str
    sections: list[ReportSection] = Field(default_factory=list)
    key_findings: list[str] = Field(default_factory=list)
    contradictory_findings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class WriterAgent(BaseAgent):
    """Produces a structured, citation-validated report from registered sources only."""

    agent_name = AgentName.WRITER
    prompt_filename = "writer.txt"

    def __init__(self, llm_provider) -> None:
        super().__init__(llm_provider=llm_provider)
        self.validator = CitationValidator()

    @staticmethod
    def with_methodology(
        sections: list[ReportSection],
        config: ResearchConfig,
        plan: ResearchPlan | None,
        web_sources: list[SourceRecord],
        academic_sources: list[AcademicPublicationRecord],
        critic_feedback: CriticFeedback | None,
        iteration: int,
    ) -> list[ReportSection]:
        """Add a factual Research Methodology section (built from the run, not by the LLM).

        The project brief requires one; the model often omits it. Every number here comes
        from the workflow state, so the section cannot describe steps that did not happen.
        """
        if any(k in s.heading.lower() for s in sections for k in ("method", "yöntem", "metodoloji")):
            return sections
        tr = config.language == OutputLanguage.TURKISH
        subtopics = plan.subtopics if plan else []
        refinements = max(0, iteration - 1)
        score = f"{critic_feedback.overall_quality_score:.0f}/100" if critic_feedback else ("yok" if tr else "n/a")
        if tr:
            body = (
                f"Bu rapor altı uzman yapay zekâ ajanı tarafından hazırlanmıştır. Planlayıcı soruyu "
                f"{len(subtopics)} alt konuya ayırdı"
                + (f" ({'; '.join(subtopics)})" if subtopics else "") + ". "
                f"Web Araştırma ajanı Tavily ile {len(plan.web_search_queries) if plan else 0} sorgu çalıştırdı ve "
                f"{len(web_sources)} web kaynağı tuttu; Akademik Araştırma ajanı arXiv'de arama yaptı ve "
                f"{len(academic_sources)} makaleyi yalnızca özet düzeyinde inceledi. Konu dışı kaynaklar analizden önce elendi.\n\n"
                f"Analiz ajanı bulguları kaynak kimlikleriyle eşleştirdi. Eleştirmen ajan araştırmayı "
                f"{score} (sezgisel) olarak puanladı ve {refinements} ek araştırma turu istedi. "
                "Metindeki her [n] atıfı, kaydedilen kaynaklara karşı kodla doğrulanmıştır."
            )
            heading = "Araştırma Yöntemi"
        else:
            body = (
                f"This report was produced by six specialized AI agents. The Planner divided the question into "
                f"{len(subtopics)} subtopics" + (f" ({'; '.join(subtopics)})" if subtopics else "") + ". "
                f"The Web Research agent ran {len(plan.web_search_queries) if plan else 0} Tavily queries and kept "
                f"{len(web_sources)} web sources; the Academic Research agent searched arXiv and kept "
                f"{len(academic_sources)} papers, read at abstract level only. Off-topic sources were excluded "
                "before analysis.\n\n"
                f"The Analysis agent linked findings to source IDs. The Critic agent scored the research {score} "
                f"(heuristic) and requested {refinements} refinement round(s). Every [n] citation in this report "
                "was validated by code against the stored sources."
            )
            heading = "Research Methodology"
        position = 1 if sections else 0
        return [*sections[:position], ReportSection(heading=heading, content=body), *sections[position:]]

    @staticmethod
    def attach_cited_sources(
        sections: list[ReportSection], bibliography: list[BibliographyEntry]
    ) -> list[ReportSection]:
        """Derive each section's cited source IDs from its inline [n] citations.

        Models sometimes fill ``cited_source_ids`` with citation numbers ("1") instead of
        source IDs ("WEB-001"), which made valid reports fail validation. The list is
        therefore computed deterministically from the text and the bibliography.
        """
        by_number = {entry.citation_number: entry.source_id for entry in bibliography}
        updated: list[ReportSection] = []
        for section in sections:
            numbers = extract_inline_citation_numbers(section.content)
            ids = [by_number[n] for n in numbers if n in by_number]
            updated.append(section.model_copy(update={"cited_source_ids": ids}))
        return updated

    @staticmethod
    def _format_markdown(
        title: str,
        executive_summary: str,
        sections: list[ReportSection],
        limitations: list[str],
        bibliography: list[BibliographyEntry],
        language: OutputLanguage,
    ) -> str:
        is_tr = language == OutputLanguage.TURKISH
        exec_heading = "Yönetici Özeti" if is_tr else "Executive Summary"
        lim_heading = "Sınırlamalar ve Araştırma Boşlukları" if is_tr else "Limitations and Research Gaps"
        ref_heading = "Kaynakça" if is_tr else "References"

        lines: list[str] = [f"# {title}", "", f"## {exec_heading}", executive_summary, ""]
        has_lim_section = False
        has_ref_section = False

        for sec in sections:
            lower_heading = sec.heading.strip().lower()
            if lower_heading in {"title", "executive summary", "yönetici özeti"}:
                continue
            if "limitation" in lower_heading or "sınırlama" in lower_heading:
                has_lim_section = True
            if lower_heading in {"references", "kaynakça"}:
                has_ref_section = True
            lines.extend([f"## {sec.heading}", sec.content.strip(), ""])

        if limitations and not has_lim_section:
            lines.append(f"## {lim_heading}")
            for lim in limitations:
                lines.append(f"- {lim}")
            lines.append("")

        if not has_ref_section:
            lines.append(f"## {ref_heading}")
            if bibliography:
                for entry in bibliography:
                    author_part = f"{', '.join(entry.authors)}. " if entry.authors else ""
                    date_part = f" ({entry.published_date})" if entry.published_date else ""
                    lines.append(
                        f"[{entry.citation_number}] {author_part}{entry.title}{date_part}. "
                        f"{entry.url} (`{entry.source_id}`)"
                    )
            else:
                lines.append(
                    "Doğrulanmış kaynak bulunamadı."
                    if is_tr
                    else "No verified sources were retrieved for this session."
                )
            lines.append("")

        return "\n".join(lines).strip() + "\n"

    def run(
        self,
        config: ResearchConfig,
        plan: ResearchPlan | None,
        web_sources: list[SourceRecord],
        academic_sources: list[AcademicPublicationRecord] | None = None,
        evidence: list[EvidenceRecord] | None = None,
        analysis: AnalysisResult | None = None,
        critic_feedback: CriticFeedback | None = None,
        iteration: int = 1,
    ) -> dict[str, Any]:
        """Generate and deterministically validate the final ResearchReport."""
        # Step 1: mark the agent as running
        exec_record, started_at = self.start_execution(
            self.agent_name,
            iteration=iteration,
            task_description=f"Writing final research report in {config.language.value}",
        )

        # Step 2: build the numbered bibliography from registered sources only
        registry = SourceRegistry.from_records(
            web_sources=web_sources,
            academic_sources=academic_sources or [],
            evidence=evidence or [],
        )
        bibliography = registry.to_bibliography()

        if registry.total_sources() == 0:
            is_tr = config.language == OutputLanguage.TURKISH
            insufficient_msg = (
                "Bu araştırma sorusu için doğrulanmış bir web veya akademik kaynak getirilemediğinden "
                "mevcut kanıtlar sonuç çıkarmak için yetersizdir."
                if is_tr
                else "No verified web or academic sources were retrieved for this query; therefore, "
                "available evidence is insufficient to support factual conclusions."
            )
            limitations = [
                insufficient_msg,
                "External search returned zero registered sources or encountered provider errors.",
            ]
            sections = [
                ReportSection(
                    heading="Bulgular" if is_tr else "Key Findings",
                    content=insufficient_msg,
                )
            ]
            markdown = self._format_markdown(
                title=plan.research_topic if plan else config.query,
                executive_summary=insufficient_msg,
                sections=sections,
                limitations=limitations,
                bibliography=[],
                language=config.language,
            )
            report = ResearchReport(
                research_id=config.research_id,
                title=plan.research_topic if plan else config.query,
                executive_summary=insufficient_msg,
                sections=sections,
                key_findings=[],
                contradictory_findings=[],
                limitations=limitations,
                bibliography=[],
                markdown_content=markdown,
                language=config.language,
            )
            validation = self.validator.validate_report(
                report=report,
                registry=registry,
                evidence_records=evidence or [],
                claims=analysis.claims if analysis else (),
            )
            report = report.model_copy(update={"citation_validation": validation})
            finished = self.finish_execution(
                exec_record,
                started_at=started_at,
                status=AgentStatus.COMPLETED,
                output_summary="Generated insufficient-evidence report (0 sources available).",
            )
            return {
                "final_report": report,
                "agent_executions": [finished],
            }

        # Build prompt with numbered citation map + untrusted source data boundaries
        source_blocks: list[str] = []
        for entry in bibliography:
            src_obj = registry.get_source(entry.source_id)
            if isinstance(src_obj, SourceRecord):
                body = src_obj.relevant_evidence or src_obj.retrieved_content
            elif isinstance(src_obj, AcademicPublicationRecord):
                body = (
                    f"[Access: {src_obj.access_level.value}, Preprint: {src_obj.is_preprint}] "
                    f"{src_obj.relevant_findings or src_obj.abstract}"
                )
            else:
                body = ""
            block = wrap_untrusted_content(
                source_id=entry.source_id,
                title=entry.title,
                url=entry.url,
                content=body,
            )
            source_blocks.append(f"Citation [{entry.citation_number}] -> {entry.source_id}:\n{block}")

        expected_sections = (
            plan.expected_sections
            if plan
            else [
                "Introduction",
                "Research Methodology",
                "Key Findings",
                "Detailed Analysis",
                "Limitations and Research Gaps",
                "Conclusion",
            ]
        )
        # Headings are suggested in the report language, so the model does not copy English ones
        expected_sections = [localize_heading(s, config.language.value) for s in expected_sections]
        language_name = SUPPORTED_LANGUAGES.get(config.language.value, "English")

        analysis_context = ""
        if analysis is not None:
            analysis_context = (
                f"\nStructured Analysis Synthesis:\n{analysis.overall_synthesis}\n"
                f"Common Findings: {analysis.common_findings}\n"
                f"Contradictions: {[c.model_dump() for c in analysis.contradictions]}\n"
                f"Limitations: {analysis.risks_and_limitations}\n"
            )
        critic_context = ""
        if critic_feedback is not None:
            critic_context = (
                f"\nCritic Quality Note (heuristic score {critic_feedback.overall_quality_score}/100): "
                f"Missing subtopics: {critic_feedback.missing_subtopics}; "
                f"Unsupported claims flagged: {critic_feedback.unsupported_claims}\n"
            )

        # Step 3: build the prompt with the [n] -> source citation map
        prompt = (
            f"Research Question: {config.query}\n"
            f"Research Objective: {plan.research_objective if plan else config.query}\n"
            f"Subtopics: {plan.subtopics if plan else []}\n"
            f"Target Language: {language_name} ({config.language.value})\n"
            f"Expected Sections: {expected_sections}\n"
            f"{analysis_context}{critic_context}\n"
            "Verified Source Registry (use ONLY these [n] citation numbers):\n"
            + "\n\n".join(source_blocks)
            + "\n\nWrite a comprehensive, balanced report using inline [n] citations."
            + language_rule(config)
        )

        try:
            # Step 4: ask the LLM to draft the report sections
            draft, llm_resp = self.llm.generate_structured(
                prompt=prompt,
                schema=_WriterDraft,
                system_prompt=self.load_system_prompt(),
            )
            localized = [
                s.model_copy(update={"heading": localize_heading(s.heading, config.language.value)})
                for s in draft.sections
            ]
            sections = self.with_methodology(
                localized, config, plan, web_sources, academic_sources or [],
                critic_feedback, iteration,
            )
            draft = draft.model_copy(update={"sections": self.attach_cited_sources(sections, bibliography)})
            merged_limitations = list(draft.limitations)
            if critic_feedback is not None and not critic_feedback.approved:
                for missing in critic_feedback.missing_subtopics:
                    note = f"Subtopic with limited coverage: {missing}"
                    if note not in merged_limitations:
                        merged_limitations.append(note)
                if critic_feedback.rationale and critic_feedback.rationale not in merged_limitations:
                    merged_limitations.append(f"Critic note (heuristic): {critic_feedback.rationale}")

            markdown = self._format_markdown(
                title=draft.title,
                executive_summary=draft.executive_summary,
                sections=draft.sections,
                limitations=merged_limitations,
                bibliography=bibliography,
                language=config.language,
            )
            report = ResearchReport(
                research_id=config.research_id,
                title=draft.title,
                executive_summary=draft.executive_summary,
                sections=draft.sections,
                key_findings=draft.key_findings,
                contradictory_findings=draft.contradictory_findings,
                limitations=merged_limitations,
                bibliography=bibliography,
                markdown_content=markdown,
                language=config.language,
            )
            # Step 5: deterministic citation validation against the source registry
            validation = self.validator.validate_report(
                report=report,
                registry=registry,
                evidence_records=evidence or [],
                claims=analysis.claims if analysis else (),
            )
            report = report.model_copy(update={"citation_validation": validation})

            # Step 6: finish telemetry and return the final report
            finished = self.finish_execution(
                exec_record,
                started_at=started_at,
                status=AgentStatus.COMPLETED,
                sources_collected=len(bibliography),
                tokens_used=llm_resp.total_tokens,
                output_summary=(
                    f"Generated report '{report.title}' with {len(bibliography)} reference(s); "
                    f"citations_valid={validation.is_valid}."
                ),
            )
            return {
                "final_report": report,
                "agent_executions": [finished],
                "api_usage": self.compute_usage_delta(
                    llm_calls=1,
                    prompt_tokens=llm_resp.prompt_tokens,
                    completion_tokens=llm_resp.completion_tokens,
                    total_tokens=llm_resp.total_tokens,
                ),
            }
        except Exception as exc:
            self.logger.exception("WriterAgent failed: %s", exc)
            # Graceful degradation: keep the research by assembling the report from the
            # Analysis Agent's (already LLM-generated, source-linked) synthesis.
            if analysis is not None and bibliography:
                report = self._report_from_analysis(config, plan, analysis, bibliography, critic_feedback, exc)
                report = report.model_copy(
                    update={
                        "citation_validation": self.validator.validate_report(
                            report=report, registry=registry, evidence_records=evidence or [],
                            claims=analysis.claims,
                        )
                    }
                )
                finished = self.finish_execution(
                    exec_record,
                    started_at=started_at,
                    status=AgentStatus.COMPLETED,
                    sources_collected=len(bibliography),
                    output_summary=(
                        "LLM unavailable for writing; assembled the report from the Analysis "
                        f"Agent's synthesis with {len(bibliography)} reference(s)."
                    ),
                    error_message=str(exc),
                )
                return {
                    "final_report": report,
                    "agent_executions": [finished],
                    "error_logs": [
                        f"WriterAgent error: {exc}",
                        "Report assembled from the Analysis Agent's synthesis because the Writer LLM "
                        "call failed (fallback report).",
                    ],
                }
            finished = self.finish_execution(
                exec_record,
                started_at=started_at,
                status=AgentStatus.FAILED,
                output_summary="Report generation failed.",
                error_message=str(exc),
            )
            return {
                "agent_executions": [finished],
                "error_logs": [f"WriterAgent error: {exc}"],
            }

    def _report_from_analysis(
        self,
        config: ResearchConfig,
        plan: ResearchPlan | None,
        analysis: AnalysisResult,
        bibliography: list[BibliographyEntry],
        critic_feedback: CriticFeedback | None,
        error: Exception,
    ) -> ResearchReport:
        """Deterministic report built from the Analysis Agent output (no LLM call)."""
        is_tr = config.language == OutputLanguage.TURKISH
        number = {entry.source_id: entry.citation_number for entry in bibliography}

        def cite(source_ids: list[str]) -> str:
            nums = sorted({number[s] for s in source_ids if s in number})
            return (" [" + ", ".join(str(n) for n in nums) + "]") if nums else ""

        all_ids = [sid for claim in analysis.claims for sid in claim.supporting_source_ids]
        sections: list[ReportSection] = [
            ReportSection(
                heading=sub.subtopic,
                content=sub.synthesis + cite(sub.supporting_source_ids)
                + ("".join(f"\n- {g}" for g in sub.gaps) if sub.gaps else ""),
            )
            for sub in analysis.subtopic_analyses
            if sub.synthesis.strip()
        ]
        if analysis.claims:
            sections.append(ReportSection(
                heading="Kanıta Dayalı İddialar" if is_tr else "Evidence-Linked Claims",
                content="\n".join(
                    f"- {c.claim_text}{cite(c.supporting_source_ids)} ({t(c.category.value.replace('_', ' '), config.language.value)})"
                    for c in analysis.claims
                ),
            ))
        if analysis.contradictions:
            sections.append(ReportSection(
                heading="Çelişkili Bulgular" if is_tr else "Contradictory Findings",
                content="\n".join(
                    f"- {c.topic}: {c.viewpoint_a}{cite(c.source_ids_a)} vs. {c.viewpoint_b}{cite(c.source_ids_b)}"
                    for c in analysis.contradictions
                ),
            ))
        note = (
            "Bu rapor, Yazar ajanının LLM çağrısı başarısız olduğu için Analiz ajanının sentezinden otomatik "
            f"olarak derlenmiştir ({type(error).__name__})."
            if is_tr
            else "This report was assembled automatically from the Analysis Agent's synthesis because the "
            f"Writer's LLM call failed ({type(error).__name__})."
        )
        limitations = [note, *analysis.risks_and_limitations]
        if critic_feedback is not None:
            limitations += [f"Subtopic with limited coverage: {m}" for m in critic_feedback.missing_subtopics]
        title = plan.research_topic if plan else config.query
        summary = analysis.overall_synthesis + cite(all_ids)
        markdown = self._format_markdown(
            title=title, executive_summary=summary, sections=self.attach_cited_sources(sections, bibliography),
            limitations=limitations, bibliography=bibliography, language=config.language,
        )
        return ResearchReport(
            research_id=config.research_id, title=title, executive_summary=summary,
            sections=self.attach_cited_sources(sections, bibliography),
            key_findings=list(analysis.common_findings),
            contradictory_findings=[f"{c.topic}: {c.viewpoint_a} vs. {c.viewpoint_b}" for c in analysis.contradictions],
            limitations=limitations, bibliography=bibliography, markdown_content=markdown, language=config.language,
        )

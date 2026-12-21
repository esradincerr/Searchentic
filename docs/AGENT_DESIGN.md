# Agent Design — Searchentic

Searchentic coordinates six specialized agents, each with a dedicated system prompt, strict Pydantic input/output contracts, and scoped tool permissions.

---

## 1. Agent Interaction Sequence

```mermaid
sequenceDiagram
    participant U as User / ResearchService
    participant P as Planner Agent
    participant W as Web Research Agent
    participant A as Academic Research Agent
    participant N as Analysis Agent
    participant C as Critic Agent
    participant R as Writer Agent

    U->>P: User Query + Mode Config + Language
    P-->>U: ResearchPlan (subtopics, web/academic queries, outline)

    par Concurrent Retrieval
        P->>W: Web search queries
        W-->>N: WebSource records + Evidence
    and
        P->>A: Academic search queries
        A-->>N: AcademicPublication records + Evidence
    end

    N->>N: Deduplicate, cluster by subtopic, detect contradictions
    N-->>C: AnalysisResult (supported facts, inferences, gaps)

    alt Insufficient evidence & retry_count < max_retries
        C-->>W: Targeted follow-up web queries
        C-->>A: Targeted follow-up academic queries
        Note over W,A: Refinement loop preserves prior sources
    else Approved or retry_count >= max_retries
        C-->>R: Approval + quality assessment + limitations
    end

    R-->>U: Grounded ResearchReport with [n] citations & bibliography
```

---

## 2. Agent Specifications

### 2.1 Planner Agent
- **Role:** Decompose the user's question into a structured research strategy.
- **Input:** `user_query`, `research_depth` (`quick` | `standard` | `deep`), `output_language` (`en` | `tr`), `include_academic`.
- **Tools:** None (pure structured reasoning via LLM).
- **Output (`ResearchPlan`):** `research_topic`, `research_objective`, `subtopics`, `web_search_queries`, `academic_search_queries`, `research_priorities`, `expected_sections`.

### 2.2 Web Research Agent
- **Role:** Retrieve current, trustworthy web sources and extract verifiable evidence.
- **Input:** `web_search_queries`, `max_sources` budget, existing `source_registry` URLs.
- **Tools:** `TavilySearchTool` (read-only web search).
- **Output:** Normalized `SourceRecord` items (`source_id`, `title`, `url`, `domain`, `author`, `published_date`, `retrieved_content`, `relevant_evidence`, `relevance_score`, `source_type`, `retrieved_at`) + `EvidenceItem` records.
- **Constraints:** Never fabricate URLs, dates, or authors; unknown fields remain `None`.

### 2.3 Academic Research Agent
- **Role:** Retrieve peer-reviewed literature and preprints from arXiv and optional OpenAlex.
- **Input:** `academic_search_queries`, `max_sources` budget.
- **Tools:** `ArxivSearchTool`, optional `OpenAlexSearchTool`.
- **Output:** `AcademicPublicationRecord` items (`paper_title`, `authors`, `publication_year`, `abstract`, `doi`, `paper_url`, `pdf_url`, `relevant_findings`, `access_level`, `publication_venue`, `is_preprint`) + `EvidenceItem` records.
- **Constraints:** Distinguish `abstract` vs `full_text` access level; clearly flag preprints as non-peer-reviewed unless published in a peer-reviewed venue.

### 2.4 Analysis Agent
- **Role:** Synthesize web and academic evidence across subtopics, compare perspectives, and surface contradictions.
- **Input:** `subtopics`, `source_registry`, `extracted_evidence`.
- **Tools:** None (structured analytical synthesis over registered evidence).
- **Output (`AnalysisResult`):** Subtopic syntheses, common findings, comparative viewpoints, contradictions, advantages/disadvantages/risks, and categorized claims (`directly_supported`, `interpretation`, `inference`, `contradictory`, `insufficient_evidence`), each linked to existing `source_id`s.

### 2.5 Critic Agent
- **Role:** Audit completeness, citation grounding, source diversity, and trigger targeted refinement when needed.
- **Input:** `research_plan`, `source_registry`, `analysis_result`, `retry_count`, `max_retries`.
- **Tools:** Deterministic `CitationValidator` summary + LLM semantic audit.
- **Output (`CriticFeedback`):** `approved`, `overall_score` (0–100 heuristic), `topic_coverage_score`, `evidence_support_score`, `source_diversity_score`, `missing_subtopics`, `unsupported_claims`, `identified_contradictions`, `recommended_improvements`, `additional_web_queries`, `additional_academic_queries`, `requires_additional_research`.
- **Constraints:** Heuristic scores are labeled clearly as automated estimates; infinite loops are prevented via `max_retries`.

### 2.6 Writer Agent
- **Role:** Produce the final well-structured report in the requested language (`en` or `tr`) strictly grounded in registered sources.
- **Input:** `research_plan`, `source_registry`, `analysis_result`, `critic_feedback`, `output_language`.
- **Tools:** Deterministic `CitationValidator` post-check.
- **Output (`ResearchReport`):** Title, Executive Summary, Introduction, Methodology, Key Findings, Detailed Analysis, Comparative Analysis, Advantages & Disadvantages, Limitations & Research Gaps, Conclusion, and numbered Bibliography (`[1]`, `[2]`, ...).

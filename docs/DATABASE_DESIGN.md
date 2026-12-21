# Database Design — Searchentic

Searchentic uses **SQLite** accessed through **SQLAlchemy 2.0** ORM with strict foreign key constraints, indexes, and cascading deletes so deleting a research session removes all dependent records cleanly.

---

## 1. Entity-Relationship Diagram

```mermaid
erDiagram
    ResearchSession ||--o{ Source : "collects"
    ResearchSession ||--o{ AcademicPublication : "retrieves"
    ResearchSession ||--o{ Evidence : "extracts"
    ResearchSession ||--o| ResearchReport : "produces"
    ResearchSession ||--o{ AgentExecution : "logs"
    ResearchSession ||--o{ ResearchIteration : "tracks"
    ResearchSession ||--o{ EvaluationResult : "evaluates"
    Source ||..o{ Evidence : "source_uid (validated in code)"
    AcademicPublication ||..o{ Evidence : "source_uid (validated in code)"

    ResearchSession {
        int id PK
        string research_id UK
        text query
        text objective
        string depth "CHECK quick|standard|deep"
        string language "CHECK en|tr"
        string status "CHECK pending|running|completed|failed"
        string architecture "multi_agent|single_agent"
        string llm_provider
        string model_name
        bool include_academic
        bool is_demo "mock providers used"
        int retry_count
        float total_duration_sec
        int total_tokens
        int total_api_calls
        float estimated_cost_usd "NULL unless pricing configured"
        json config_json "ResearchConfig (no secrets)"
        json plan_json
        json analysis_json
        json quality_assessment_json
        json api_usage_json
        json error_logs_json
        datetime created_at
        datetime completed_at
    }

    Source {
        int id PK
        int session_id FK
        string source_uid "WEB-001"
        text title
        text url
        text normalized_url
        string domain
        text author "NULL = unknown"
        string published_date "NULL = unknown"
        string source_type
        float relevance_score "CHECK 0..1"
        text content
        text relevant_evidence
        datetime retrieved_at
    }

    AcademicPublication {
        int id PK
        int session_id FK
        string source_uid "ACAD-001"
        text title
        json authors
        int publication_year
        text abstract
        string doi "normalized"
        text paper_url
        text pdf_url
        string access_level "CHECK abstract|full_text"
        string provider
        text venue
        bool is_preprint
        float relevance_score
        text relevant_findings
        datetime retrieved_at
    }

    Evidence {
        int id PK
        int session_id FK
        string evidence_uid "EV-WEB-001-01"
        string source_uid
        text subtopic
        text excerpt
        text relevance_note
        float confidence "CHECK 0..1"
    }

    ResearchReport {
        int id PK
        int session_id FK "UNIQUE"
        text title
        string language
        text executive_summary
        text markdown_content
        json sections
        json key_findings
        json contradictory_findings
        json limitations
        json bibliography
        json citation_validation
        bool citations_valid
        datetime generated_at
    }

    AgentExecution {
        int id PK
        int session_id FK
        string agent_name
        int iteration
        string status "CHECK pending|running|completed|skipped|failed"
        text task_description
        float duration_sec
        int sources_collected
        int tokens_used
        text output_summary
        text error_message
        datetime started_at
        datetime completed_at
    }

    ResearchIteration {
        int id PK
        int session_id FK
        int iteration_number "UNIQUE per session"
        float overall_quality_score "heuristic"
        float topic_coverage_score
        float evidence_support_score
        float source_diversity_score
        bool approved
        bool requires_additional_research
        json feedback "CriticFeedback"
        datetime created_at
    }

    EvaluationResult {
        int id PK
        int session_id FK
        string benchmark_run_id
        string benchmark_question_id
        string architecture_type "CHECK single_agent|multi_agent"
        string model_name
        float topic_coverage
        float citation_validity
        float evidence_support
        float source_diversity
        float unsupported_claim_rate
        float execution_time_sec
        int api_calls
        int total_tokens
        float estimated_cost_usd
        json metric_provenance
        json human_review
        datetime created_at
    }
```

---

## 2. Integrity & Indexing Rules

- **Foreign keys + cascades:** `PRAGMA foreign_keys=ON` runs on every SQLite connection, and every child table uses `ON DELETE CASCADE`. Deleting a session (through the ORM or raw SQL) leaves no orphaned rows. Tests cover both paths.
- **Unique constraints:** `research_sessions.research_id`; `(session_id, source_uid)` on `sources` and `academic_publications`; `(session_id, evidence_uid)` on `evidences`; `(session_id, iteration_number)` on `research_iterations`; `session_id` on `research_reports`.
- **CHECK constraints:** enumerated values (depth, language, statuses, access level, architecture) and score ranges (0–1).
- **Evidence → source link:** `Evidence.source_uid` can point to a web *or* an academic row, so a single FK is not possible. `ResearchRepository.save_snapshot` validates the link in code and refuses orphan evidence. Skipped records are reported as warnings and stored in `error_logs_json`.
- **Indexes:** `research_sessions(created_at)`, `research_sessions(status)`, `sources(normalized_url)`, `academic_publications(doi)`, `evidences(session_id, source_uid)`, `agent_executions(agent_name)`, plus every `session_id` FK.
- **Transactions:** `get_session()` commits once per service operation and rolls back on any exception. A failed save (e.g. a duplicate source ID) leaves no partial session.
- **Timezones:** all timestamps are written in UTC. SQLite drops tzinfo, so repositories re-attach UTC on read.

## 3. Access Pattern

The research session is the aggregate root. `ResearchRepository` stores and loads a whole
`ResearchSnapshot` (`models/session.py`):

1. `save_snapshot(snapshot)` inserts or fully replaces the session and its child rows (idempotent).
2. `get_snapshot(research_id)` returns a detached Pydantic snapshot, never ORM rows.
3. `list_summaries(search, status)` searches query, objective and report title. `%` and `_` are matched literally.
4. `delete(research_id)` cascades to all child tables.

`ResearchService` saves a `running` snapshot before the workflow starts and the final snapshot afterwards.
A session that crashes mid-run is therefore still visible in the history, with status `failed`.

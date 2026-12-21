# System Architecture — Searchentic

## 1. High-Level Architecture

Searchentic follows a layered modular architecture separating orchestration, agent reasoning, external retrieval/validation tools, persistence, business services, evaluation, and presentation.

```mermaid
flowchart TB
    subgraph UI["Presentation Layer (Streamlit)"]
        MainPage["Main Research Page & Agent Activity Panel"]
        ResultsPage["Results & Source Inspector"]
        HistoryPage["Research History"]
        AnalyticsPage["Analytics & Cost Metrics"]
        SettingsPage["Configuration & Mode Settings"]
    end

    subgraph Services["Application Service Layer"]
        ResearchSvc["ResearchService"]
        ReportSvc["ReportService"]
        ExportSvc["ExportService (PDF / MD / JSON)"]
        MetricsSvc["MetricsService"]
    end

    subgraph Orchestration["LangGraph Workflow Engine"]
        Graph["Multi-Agent StateGraph"]
        SingleGraph["Single-Agent Baseline"]
        State["Typed ResearchState + Safe Reducers"]
    end

    subgraph Agents["Specialized AI Agents"]
        Planner["Planner Agent"]
        WebAgent["Web Research Agent"]
        AcadAgent["Academic Research Agent"]
        Analyst["Analysis Agent"]
        Critic["Critic Agent"]
        Writer["Writer Agent"]
    end

    subgraph Tools["Deterministic Tools & Providers"]
        LLM["LLM Provider Factory (Gemini / OpenAI / Groq / Ollama / Mock)"]
        Tavily["Tavily Search Client"]
        Arxiv["arXiv & OpenAlex Clients"]
        Registry["Central Source Registry & Citation Validator"]
    end

    subgraph Persistence["Storage Layer (SQLite + SQLAlchemy)"]
        DB["Searchentic SQLite DB"]
    end

    UI --> Services
    Services --> Orchestration
    Services --> Persistence
    Orchestration --> Agents
    Agents --> LLM
    Agents --> Tools
    Registry --> Persistence
```

---

## 2. Multi-Agent Research Workflow

The primary workflow uses **LangGraph** `StateGraph` with parallel fan-out for independent retrieval and conditional routing for critic-driven refinement.

```mermaid
flowchart TD
    Start(["User Research Query"]) --> Planner["Planner Agent"]
    Planner --> Web["Web Research Agent (Tavily)"]
    Planner --> Acad["Academic Research Agent (arXiv / OpenAlex)"]
    Web --> Join["Analysis Agent"]
    Acad --> Join
    Join --> Critic["Critic Agent"]
    Critic --> Decision{"Is research sufficient or max retries reached?"}
    Decision -- "No (Refine)" --> RefineDispatch["Dispatch Follow-Up Queries"]
    RefineDispatch --> WebRefine["Web Research Agent"]
    RefineDispatch --> AcadRefine["Academic Research Agent"]
    WebRefine --> Join
    AcadRefine --> Join
    Decision -- "Yes (Approved or Budget Exhausted)" --> Writer["Writer Agent"]
    Writer --> Validate["Deterministic Citation Validation"]
    Validate --> End(["Final Research Report"])
```

---

## 3. Core Architectural Principles

1. **Deterministic Grounding Over Blind LLM Trust:**
   - All URLs, DOIs, publication metadata, and `[n]` citation identifiers are managed by `SourceRegistry` and `CitationValidator`.
   - The Critic Agent performs semantic evaluation (coverage, contradictions, support quality), while deterministic Python validators verify structural integrity (existence of cited IDs, URL normalization, duplicate removal).
2. **Parallelism Without Data Races:**
   - `WebResearchAgent` and `AcademicResearchAgent` run concurrently and return delta updates merged through custom reducer functions in `workflows/state.py` (`merge_web_sources`, `merge_academic_sources`, `merge_evidence_records`, `merge_dicts`, `accumulate_usage`, `append_execution_records`).
3. **Graceful Degradation:**
   - If an optional provider (e.g., OpenAlex or even arXiv during a transient outage) fails, the error is logged into `ResearchState.error_logs` and surfaced in the UI and report limitations while allowing available evidence to proceed.
4. **Prompt Injection Defense:**
   - External snippets and abstracts are treated strictly as untrusted data, stripped of instruction-like control markers, and wrapped in XML/fenced data boundaries inside agent prompts.
5. **Security & Privacy:**
   - API keys remain in `.env` / process environment variables and are never persisted to SQLite, exported JSON/PDF files, or rendered in the Streamlit frontend.

---

## 4. Data Flow, Progress Events and Persistence

```mermaid
sequenceDiagram
    participant UI as Streamlit / CLI
    participant RS as ResearchService
    participant G as LangGraph workflow
    participant DB as SQLite (ResearchRepository)
    UI->>RS: run(config, on_event)
    RS->>DB: save "running" snapshot
    RS->>G: stream(stream_mode=[tasks, updates, values])
    G-->>RS: task started / node update / state values
    RS-->>UI: WorkflowEvent (real start / finish per agent)
    RS->>RS: build ResearchSnapshot from final state (secrets redacted)
    RS->>DB: save final snapshot (idempotent, atomic)
    RS-->>UI: ResearchSnapshot
```

- `ResearchSnapshot` (`models/session.py`) is the single hand-off format between workflow, database, exports and UI. Read methods return snapshots, never ORM rows.
- A crash inside the graph is caught, recorded in `error_logs`, and persisted with status `failed`. A persistence failure is reported in `error_logs` instead of being swallowed.
- Exports (`services/export_service.py`) render Markdown, JSON and PDF directly from a snapshot.

## 5. Evaluation Architecture (System A vs System B)

```mermaid
flowchart LR
    Q["benchmark_questions.json"] --> R["BenchmarkRunner"]
    R -->|same config, model, tools| A["System A: build_single_agent_graph"]
    R -->|same config, model, tools| B["System B: build_multi_agent_research_graph"]
    A --> S["ResearchService (persisted, architecture=single_agent)"]
    B --> S2["ResearchService (persisted, architecture=multi_agent)"]
    S --> M["evaluation/metrics.py"]
    S2 --> M
    M --> E["evaluation_results table"]
    E --> C["evaluation/comparison.py: paired stats, charts"]
    E --> H["Benchmark page: blind human review"]
```

Both systems run through the same `ResearchService`, so telemetry, persistence and metrics are identical by construction. Only the graph differs.

## 6. Deployment

- Local: `streamlit run app.py` (bound to localhost via `.streamlit/config.toml`).
- Container: `Dockerfile` + `docker-compose.yml` (non-root user, named volumes for the database and reports, API keys from `.env` at runtime, port published on `127.0.0.1` only).


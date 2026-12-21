# Project Plan — Searchentic (P04 — Multi-Agent Research Assistant)

## 1. Workspace Inspection Summary

- **Workspace path:** `<project folder>`
- **Initial state:** Empty workspace directory (no pre-existing source files, no `.git` repository).
- **Available runtime:** Python `3.14.2` (`python.exe`), `git` (`C:\Program Files\Git\cmd\git.exe`).
- **Pre-installed global packages observed:** `pydantic 2.12.5`, `SQLAlchemy 2.0.45`, `httpx 0.28.1`, `requests 2.32.5`, `openai 2.11.0`, `google-generativeai 0.8.6`, `matplotlib 3.10.8`.
- **Missing project dependencies to install in `.venv`:** `langgraph`, `langchain-core`, `langchain-google-genai`, `langchain-openai`, `langchain-groq`, `langchain-ollama`, `tavily-python`, `arxiv`, `streamlit`, `reportlab`, `plotly`, `python-dotenv`, `pytest`, `tenacity` (or built-in retry/backoff), `pydantic-settings`.
- **Environment credentials check:** `GOOGLE_API_KEY`, `GEMINI_API_KEY`, `TAVILY_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY`, and `OLLAMA_BASE_URL` are not currently set in the environment.

---

## 2. Required External API Credentials

| Credential / Env Var | Service | Requirement Level | Purpose |
|---|---|---|---|
| `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) | Google Gemini API | Primary LLM (required for live Gemini runs) | Powers all six specialized agents and single-agent baseline |
| `TAVILY_API_KEY` | Tavily Search API | Required for live web research | Real-time web search, snippets, and source metadata |
| `OPENAI_API_KEY` | OpenAI API | Optional alternative LLM | Supports switching provider to OpenAI |
| `GROQ_API_KEY` | Groq API | Optional alternative LLM | Supports fast inference via Groq |
| `OLLAMA_BASE_URL` | Local Ollama Server | Optional local LLM | Offline/local LLM execution (default `http://localhost:11434`) |
| `OPENALEX_EMAIL` | OpenAlex API (Polite Pool) | Optional | Higher rate limits when querying OpenAlex alongside arXiv |

> **Security Policy:** All credentials are loaded exclusively via `.env` / environment variables, masked in diagnostics, and never stored in SQLite, logs, JSON exports, or Streamlit UI state. Mock providers (`MockLLMProvider`, mocked search clients) enable full development and automated CI testing without paid API calls.

---

## 3. Major Architectural Decisions

1. **LangGraph Orchestration with Typed Shared State & Safe Reducers:**
   - The multi-agent pipeline uses `langgraph.graph.StateGraph` with a `TypedDict` state schema (`ResearchState`) backed by Pydantic v2 domain models.
   - Because `WebResearchAgent` and `AcademicResearchAgent` execute concurrently via fan-out from `PlannerAgent` and fan-in into `AnalysisAgent`, shared collections (`web_sources`, `academic_sources`, `extracted_evidence`, `agent_executions`, `error_logs`, `api_usage`) use explicit additive/merge reducers (`Annotated[..., reducer]`) to prevent concurrent write collisions.
2. **Deterministic Source Registry & Structural Citation Validation:**
   - LLM agents never invent source IDs or references. A deterministic `SourceRegistry` assigns stable IDs (`WEB-001`, `ACAD-001`, etc.), normalizes URLs/DOIs, deduplicates across iterations, and validates every `[n]` inline citation against actual registered sources before report finalization.
   - Untrusted external web/academic text is isolated inside structured data containers and sanitized before prompt inclusion to mitigate indirect prompt injection.
3. **Provider Abstraction via Strategy + Factory Pattern:**
   - `BaseLLMProvider` defines a unified interface (`generate`, `generate_structured`, `health_check`, token/cost metadata extraction) wrapping LangChain chat models (`ChatGoogleGenerativeAI`, `ChatOpenAI`, `ChatGroq`, `ChatOllama`) plus a deterministic `MockLLMProvider` for offline testing and demo mode.
4. **Configurable Research Modes & Hard Budgets:**
   - Research modes (`Quick`, `Standard`, `Deep`) are defined as declarative Pydantic configuration profiles (`ResearchModeProfile`) controlling subtopics, query limits, target sources, retry limits, and API/token budgets.
5. **Clean Persistence & Separation of Concerns:**
   - SQLAlchemy 2.0 ORM with SQLite (`ResearchSession`, `Source`, `AcademicPublication`, `Evidence`, `ResearchReport`, `AgentExecution`, `ResearchIteration`, `EvaluationResult`) uses cascade-delete relationships so deleting a session cleans up all dependent records.
   - Business logic lives in `services/`, keeping Streamlit `ui/` strictly focused on presentation and live event streaming.
6. **Comparable Academic Evaluation Harness (System A vs System B):**
   - Both the single-agent baseline (`build_single_agent_graph`) and the multi-agent system (`build_multi_agent_research_graph`) share the exact same LLM provider instance, search tools, source registry, and budget constraints so benchmark comparisons across the 10+ domain questions remain methodologically fair.

---

## 4. Phased Implementation Plan & Task Checklist

### Phase 1 — Foundation (Completed)
- [x] Inspect workspace and environment
- [x] Create architecture, design, and planning documentation (`docs/` and `README.md`)
- [x] Initialize Git repository, `.gitignore`, `.env.example`, and directory skeleton
- [x] Set up Python `.venv` and install verified compatible dependencies (`requirements.txt`, `pyproject.toml`)
- [x] Implement centralized configuration & research mode presets (`config.py`)
- [x] Implement Pydantic v2 domain models (`models/research.py`, `source.py`, `evidence.py`, `report.py`, `evaluation.py`)
- [x] Implement LLM provider abstraction (`providers/llm_provider.py`, `gemini_provider.py`, `alternative_providers.py`, `provider_factory.py`)
- [x] Implement foundational unit tests (`tests/unit/test_config.py`, `test_models.py`, `test_providers.py`) and verify with `pytest`

### Phase 2 — Minimum Viable Product (Completed)
- [x] Implement Tavily web search wrapper with retry/backoff and prompt-injection sanitization (`tools/web_search.py`)
- [x] Implement centralized `SourceRegistry` and deterministic `CitationValidator` (`tools/source_registry.py`, `tools/citation_validator.py`)
- [x] Implement `PlannerAgent`, `WebResearchAgent`, and `WriterAgent` + prompts
- [x] Build initial MVP `StateGraph` (`Planner -> WebResearch -> Writer`)
- [x] Add MVP integration & unit tests with mocked Tavily/LLM responses

### Phase 3 — Complete Multi-Agent Architecture (Completed)
- [x] Implement arXiv + optional OpenAlex academic search (`tools/academic_search.py`) and `SourceValidator`
- [x] Implement `AcademicResearchAgent`, `AnalysisAgent`, and `CriticAgent` + prompts
- [x] Upgrade `workflows/state.py`, `workflows/routing.py`, and `workflows/research_graph.py` for concurrent Web+Academic execution and Critic refinement loop
- [x] Enforce API call, token, source, and retry budgets across iterations
- [x] Test parallel state merging, conditional routing, retry limits, and injection resistance

### Phase 4 — Persistence and Reporting (Completed)
- [x] Implement SQLAlchemy ORM schema and session management (`database/database.py`, `database/models.py`)
- [x] Implement repositories with cascade delete and history search (`database/repositories.py`)
- [x] Implement Markdown, JSON, and Unicode-safe Turkish-compatible ReportLab PDF export (`services/export_service.py`)
- [x] Implement `ResearchService`, `ReportService`, and `MetricsService`
- [x] Add database and export tests

### Phase 5 — User Interface (Completed)
- [x] Build custom Streamlit theme and reusable components (`ui/styles/`, `ui/components/`)
- [x] Build Main Research Page with real-time LangGraph execution events and Agent Activity Panel
- [x] Build Research Results Page with expandable source cards, contradictions, and citation links
- [x] Build Research History, Analytics, and Settings pages
- [x] Verify UI flows using browser testing

### Phase 6 — Academic Evaluation (Completed; live benchmark pending API keys)
- [x] Implement Single-Agent baseline (`workflows/single_agent_graph.py`)
- [x] Create 10+ multi-domain benchmark questions with review criteria (`evaluation/benchmark_questions.json`)
- [x] Implement automatic metrics, manual evaluation workflow, and optional LLM-as-a-judge separation (`evaluation/metrics.py`)
- [x] Implement `benchmark_runner.py` and `comparison.py` with Plotly charts & tables

### Phase 7 — Final Quality Assurance (Completed; Docker image not built locally)
- [x] Run full Pytest suite (unit, integration, end-to-end)
- [x] Security, secret-leak, and dependency audit
- [x] Add `Dockerfile` and `docker-compose.yml`
- [x] Verify clean-environment installation and finalize all documentation

---

## 5. Identified Technical Risks & Mitigations

| Risk | Impact | Likelihood | Mitigation |
|---|---|---|---|
| **Python 3.14 wheel compatibility** (e.g., `pyarrow`, `reportlab`, `pydantic-core`, `grpcio`) | High | Medium | Test exact package installation in `.venv` during Phase 1; pin compatible versions or substitute pure-Python/compatible alternatives where needed before building downstream modules. |
| **LangChain/LangGraph version drift** | Medium | Medium | Verify installed APIs directly in the environment (`StateGraph`, `ChatGoogleGenerativeAI`, structured output) and pin tested minor ranges in `requirements.txt`. |
| **Gemini model name deprecation** | Medium | Medium | Keep default model identifier configurable in `.env` and `config.py` (defaulting to current active Gemini Flash/Pro identifiers) and validate gracefully. |
| **Parallel LangGraph state overwrite** | High | Medium | Enforce `Annotated[list, reducer]` and `Annotated[dict, merge_dict]` on every field written by parallel or iterative nodes, tested explicitly in Phase 3. |
| **Prompt injection from scraped web pages** | High | High | Wrap external content in explicit untrusted-data delimiters, strip/neutralize control directives, and rely on deterministic registry validation rather than LLM trust for citations/URLs. |
| **Turkish character rendering in PDFs** | Medium | Medium | Resolved: the Bitstream Vera family bundled with ReportLab covers all Turkish letters; registered explicitly and verified by extracting the generated PDF text with `pypdf` in tests. |
| **API rate limits & transient network failures** | Medium | High | Implement exponential backoff with jitter, request timeouts, partial-failure degradation (e.g., continuing with web sources if arXiv/OpenAlex fails), and strict budget caps. |

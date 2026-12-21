# Development Progress Log — Searchentic

This document tracks incremental progress across all seven implementation phases.

---

## Phase 1 — Foundation (Completed)
- **Date:** 2026-11-25
- **Completed:**
  - Inspected workspace (`<project folder>`), verified Python `3.14.2` and `git`.
  - Initialized Git repository, `.gitignore`, `.env.example`, `pyproject.toml`, and `requirements.txt`.
  - Created `.venv` and installed core dependencies (`langgraph`, `langchain-core`, `langchain-google-genai`, `langchain-openai`, `langchain-groq`, `langchain-ollama`, `pydantic`, `pydantic-settings`, `tavily-python`, `arxiv`, `sqlalchemy`, `streamlit`, `plotly`, `reportlab`, `pytest`).
  - Created core planning and architecture documentation:
    - `README.md`
    - `docs/PROJECT_PLAN.md`
    - `docs/ARCHITECTURE.md`
    - `docs/AGENT_DESIGN.md`
    - `docs/DATABASE_DESIGN.md`
    - `docs/EVALUATION_METHODOLOGY.md`
    - `docs/DEMO_GUIDE.md`
  - Implemented centralized configuration and research mode profiles (`config.py`).
  - Implemented Pydantic v2 domain schemas (`models/research.py`, `models/source.py`, `models/evidence.py`, `models/report.py`, `models/evaluation.py`).
  - Implemented LLM provider abstraction with exponential backoff, structured JSON fallback, and factory (`providers/llm_provider.py`, `providers/gemini_provider.py`, `providers/alternative_providers.py`, `providers/provider_factory.py`).
  - Implemented CLI diagnostics entrypoint (`main.py`).
  - Wrote and passed Phase 1 unit tests (`tests/unit/test_config.py`, `tests/unit/test_models.py`, `tests/unit/test_providers.py`) and verified `MockLLMProvider` diagnostics.
- **Note on Live Credentials:** `GOOGLE_API_KEY` / `GEMINI_API_KEY` and `TAVILY_API_KEY` are not yet configured in the environment, so live Gemini API connectivity was not exercised in Phase 1; verified via `MockLLMProvider` and mocked retry tests.

---

## Phase 2 — Minimum Viable Product (Completed)
- **Date:** 2026-11-25
- **Completed:**
  - Implemented web search abstraction, Tavily API wrapper with exponential backoff, and prompt-injection sanitization (`tools/web_search.py`).
  - Implemented centralized `SourceRegistry` (`tools/source_registry.py`) with URL/DOI normalization and duplicate detection.
  - Implemented deterministic `CitationValidator` (`tools/citation_validator.py`) checking inline `[n]` citations, unreferenced bibliography entries, and source IDs.
  - Created agent system prompts (`prompts/planner.txt`, `prompts/web_researcher.txt`, `prompts/writer.txt`) and implemented `BaseAgent`, `PlannerAgent`, `WebResearchAgent`, and `WriterAgent`.
  - Implemented typed LangGraph `ResearchState` with parallel-safe reducers (`workflows/state.py`) and initial MVP `StateGraph` (`workflows/research_graph.py`).
  - Updated `main.py` CLI to run MVP queries end-to-end (`--query ... --provider mock --mock-search`).
  - Added and passed Phase 2 unit and integration tests (`tests/unit/test_tools.py`, `tests/unit/test_agents_mvp.py`, `tests/integration/test_mvp_workflow.py`).

## Phase 3 — Complete Multi-Agent Architecture (Completed)
- **Date:** 2026-11-25
- **Completed:**
  - Implemented `ArxivSearchClient`, `OpenAlexSearchClient`, `CompositeAcademicSearchClient`, and `MockAcademicSearchClient` (`tools/academic_search.py`), preserving `access_level=abstract` and `is_preprint` flags without overstatement.
  - Implemented deterministic `SourceValidator` (`tools/source_validator.py`) and scoped `SourceRegistry` evidence IDs (`EV-<source_id>-<seq>`) to guarantee zero collisions across parallel branches.
  - Created prompts (`prompts/academic_researcher.txt`, `prompts/analyst.txt`, `prompts/critic.txt`) and implemented `AcademicResearchAgent`, `AnalysisAgent`, and `CriticAgent`.
  - Built full 6-agent `StateGraph` (`workflows/research_graph.py` + `workflows/routing.py`) with concurrent `WebResearch` + `AcademicResearch` fan-out/fan-in, conditional Critic refinement loop, retry-limit enforcement, and `iteration_history` tracking.
  - Updated `main.py` CLI to run the 6-agent workflow (`--mode multi`) and added Phase 3 unit & integration tests (`tests/unit/test_academic_and_critic.py`, `tests/integration/test_multi_agent_workflow.py`).

## Phase 4 — Persistence and Reporting (Completed)
- **Date:** 2026-11-25
- **Starting point:** An earlier draft of the database/export layer existed but could not be imported: it imported a non-existent `config.settings` and `build_research_graph`, read Critic scores with the wrong keys, never saved evidence, returned ORM rows outside their session, and its PDF had no page numbers. Its tests failed at collection.
- **Completed:**
  - Rebuilt the ORM schema (`database/models.py`): native JSON columns, CHECK/UNIQUE constraints, indexes, `ON DELETE CASCADE` on every child table, plus fields that were missing (key findings, contradictions, citation validation, analysis, API usage, `is_demo`, etc.).
  - Lazy, re-configurable engine with SQLite FK/WAL pragmas and atomic `get_session()` transactions (`database/database.py`).
  - Added the `ResearchSnapshot` aggregate (`models/session.py`): one typed, secret-free hand-off between workflow, database, exports and UI.
  - Repositories (`database/repositories.py`): `ResearchRepository` for idempotent save/load/search/delete of the whole session, with evidence→source integrity checks; `EvaluationRepository` for Phase 6.
  - `ResearchService` (`services/research_service.py`): shared component wiring for CLI and UI; real progress events from LangGraph `stream_mode=["tasks","updates","values"]`; a `running` snapshot saved before execution; crash and persistence failures reported in `error_logs`, never swallowed.
  - `ReportService` (history, search, open, delete including exported files) and deterministic re-validation of stored citations, which also detects tampered bibliography URLs/titles and duplicate numbers.
  - `MetricsService`: analytics from stored data only; token and cost figures are `None` when unavailable (cost only when `LLM_*_COST_PER_MILLION_TOKENS` is configured).
  - `ExportService`: Markdown, JSON (sources, evidence, quality, agent metrics, usage; schema v1.0) and PDF (ReportLab + bundled Bitstream Vera, Turkish glyphs verified; "Page X of Y" footers; EN/TR labels; demo-mode banner; heuristic-quality appendix). Configured API key values are redacted from every format as a safety net.
  - CLI rewritten on top of `ResearchService`, with lecture-style iteration output and `--export`, `--history`, `--show`, `--export-id`, `--delete`, `--no-save`.
- **Course alignment (requested by the user):** code follows the SENG 481 lecture style (agents shaped like `nn.Module`, numbered step comments, epoch-style CLI output). Added `tools/text_similarity.py`, a from-scratch Week 6 TF-IDF + cosine/Euclidean implementation used for near-duplicate source detection and lexical subtopic coverage in `SourceValidator` → Critic prompt. See `docs/COURSE_MAPPING.md`.
- **Fixes:** the mock academic client used Python's per-process randomized `hash()` for paper IDs and now uses `zlib.crc32`.
- **Tests:** `tests/unit/test_database.py`, `test_export.py`, `test_report_and_metrics.py`, `test_text_similarity.py`, `tests/integration/test_persistence.py`, `tests/end_to_end/test_cli.py`. Full suite: **84 passed** (`pytest`, offline, mock providers only). PDF text is verified with `pypdf` (new dev dependency).
- **Known limitations:**
  - Vera covers Latin scripts (incl. Turkish) only; CJK/Arabic titles of retrieved sources would render as missing glyphs.
  - TF-IDF signals are lexical (no synonyms).
  - Schema changes have no migrations; delete an old `researchai.db` created before Phase 4.
  - Live Gemini/Tavily runs are still unverified (no API keys configured).

## Phase 5 — User Interface (Completed)
- **Date:** 2026-11-25
- **Completed:**
  - `app.py` with `st.navigation` grouped pages (Research, Library, Configuration), a sidebar with the active configuration and demo/live status, and custom light/dark themes (`.streamlit/config.toml`, `ui/styles/theme.css`). The server binds to localhost only and usage statistics are disabled.
  - **New research** (`ui/pages/research.py`): question input with examples, depth/language/academic/offline-search controls, per-run overrides of the mode profile, a credential check that blocks unsafe runs, and a live **Agent Activity panel** (`ui/components/agent_panel.py`) driven only by real `WorkflowEvent`s (status, task, duration, sources, iteration, summary, event log).
  - **Results** (`ui/components/results.py`): header metrics and badges; tabs for Report, Findings (summary, key findings, contradictions, limitations, unresolved Critic issues), Sources (expandable cards with evidence excerpts and access level), Quality (heuristic Critic scores vs. deterministic citation re-validation + TF-IDF lexical coverage), Agents (cards, real execution timeline, telemetry table, API usage) and Export (PDF/MD/JSON downloads).
  - **History**: search, status filter, open, lazy per-format downloads, and delete behind a confirmation dialog (also removes exported files).
  - **Analytics**: metrics and Plotly charts computed only from stored sessions; tokens/cost show "not reported"/"not configured" instead of invented values.
  - **Settings**: credential status (never values), provider/model, defaults, academic preferences. Preferences are saved to the git-ignored `data/ui_settings.json`, never with secrets.
- **Verification:**
  - Headless UI tests with Streamlit `AppTest` (`tests/end_to_end/test_ui.py`): every page renders, a mock research run from the UI persists and shows results, a live provider without keys is blocked, and History/Results show stored sessions.
  - Manual check in the browser: research run, live agent cards, all result tabs, history open/delete-with-confirmation, analytics and settings.
  - Full suite: **88 passed**.
- **Bugs found and fixed during browser verification:**
  - The lexical-coverage corpus now also includes source texts.
  - The stemmer reduced "findings" and "finding" to different forms (fixed).
  - Long chart labels are truncated (full text on hover).
  - The duplicate report title was removed.
  - Sub-10ms duration labels no longer show as "0.00".
  - `.gitignore` now covers SQLite WAL files.
- **Known limitations:**
  - Streamlit runs the research in the page's script thread, so navigating away during a run cancels the UI updates (the run's persisted `running` record stays visible in History).
  - Preferences are per machine, not per user (no authentication by design).

## Phase 6 — Academic Evaluation (Completed; live benchmark not yet run)
- **Date:** 2026-11-25
- **Completed:**
  - **System A baseline** (`agents/single_agent.py`, `prompts/single_agent.txt`, `workflows/single_agent_graph.py`): one agent, one prompt. It uses the same LLM, search clients, SourceRegistry, CitationValidator and budgets as System B, but has no specialist roles, no parallel branches and no Critic loop. It runs through the same `ResearchService` and is persisted with `architecture=single_agent`.
  - **Dataset** (`evaluation/benchmark_questions.json`): 12 questions, 8 domains, each with expected subtopics and a reviewable criteria checklist.
  - **Metrics** (`evaluation/metrics.py`):
    - citation validity (precision, deterministic, URL-checked);
    - topic coverage (recall via TF-IDF cosine);
    - evidence support and unsupported claim rate (lexical);
    - source diversity (normalized Shannon entropy);
    - time, API calls, tokens and cost (n/a unless configured).

    Every metric carries a provenance label.
  - **Comparison** (`evaluation/comparison.py`): per-system mean/std, paired win/tie/loss respecting metric direction, an exact sign test, Markdown tables and Plotly charts.
  - **Runner** (`evaluation/benchmark_runner.py`):
    - counterbalanced order;
    - optional LLM judge;
    - results stored in `evaluation_results` (new `llm_judge`/`details` columns) and written to `reports/benchmarks/<run_id>/`;
    - `--dry-run` budget plan;
    - live runs refused without `--allow-live`.
  - **Benchmark page** (`ui/pages/benchmark.py`): run selector, demo warning, comparison charts and tables, per-question dumbbell chart, open session, and **blind human review** (randomized Report 1/2, criteria checklist, 1–5 scores).
  - **Database:** a lightweight SQLite forward migration adds new nullable columns to existing databases. Nullable JSON columns now store SQL NULL (`none_as_null=True`).
- **Bugs found by the new tests:**
  - The judge used a mock without demo mode, so judging silently failed. It was logged, never stored as a fake score.
  - JSON `None` was stored as `'null'`, which inflated the human-review counts.
  - The Critic-note label leaked the system identity in blind review.
- **Tests:** `tests/unit/test_evaluation_metrics.py`, `tests/integration/test_benchmark.py`, plus a Benchmark page test in `tests/end_to_end/test_ui.py`. Full suite: **102 passed**.
- **Verification:** offline demo benchmark (3 questions) run from the UI and CLI. Live-run guard and dry-run checked. The demo data created during verification was deleted afterwards.
- **Not done:** no live benchmark (no API keys). `docs/EVALUATION_METHODOLOGY.md` §9 stays empty until a real run; mock results are not findings.

## Phase 7 — Final Quality Assurance (Completed)
- **Date:** 2026-11-25
- **Static analysis:** `ruff` (pyflakes, bugbear, pylint errors) is clean. Fixed:
  - `zip()` calls without `strict=` (6);
  - an unused variable in the Writer;
  - `BaseAgent` had no abstract method; `run()` is now abstract, like `nn.Module.forward`.
- **Security review:**
  - **Fixed, prompt injection:** retrieved text could contain `</untrusted_source>` and escape its untrusted-data boundary, and an unescaped quote in a URL could break the tag. Boundary tags inside content are now neutralized and attributes escaped (regression test added).
  - **Fixed, secret leakage:** provider error messages were stored in `error_logs` (DB, UI, logs) without redaction. `Settings.redact()` now cleans error logs before persistence, a `SecretRedactingFilter` cleans every log record, and exports reuse the same mechanism. Tests cover all three paths.
  - Secret scan of the project: no keys present; no `.env` file. `.gitignore` covers `.env`, databases incl. WAL files, data, reports, benchmarks and caches.
  - The Streamlit server binds to localhost; usage statistics are disabled; Docker publishes the port on `127.0.0.1` only and runs as a non-root user.
- **Dependencies:**
  - `requirements.txt` previously allowed versions that lack APIs the code uses (e.g. `streamlit>=1.41`). Ranges are now anchored at the tested versions with upper bounds at the next major.
  - Test tools are split into `requirements-dev.txt`; the exact tested environment is in `requirements-lock.txt`.
  - Removed the unused `pytest-asyncio`. Added `pytest-cov` and `ruff`.
- **Docker:** `Dockerfile` (python:3.12-slim, non-root, healthcheck), `docker-compose.yml` (named volumes, `.env` at runtime), `.dockerignore` (no secrets or data in the build context). *Not built locally: Docker is not installed on the development machine.*
- **Live tests:** `tests/integration/test_live_providers.py` (Gemini, Tavily, arXiv, end-to-end). Skipped unless `RUN_LIVE_TESTS=1` and the key is configured. The arXiv test was run live and passed (real publications, abstract-level access).
- **Documentation:**
  - `ARCHITECTURE.md`: reducer names corrected; data-flow/persistence, evaluation and deployment sections added.
  - `PROJECT_PLAN.md`: checklist updated, stale names and font plan fixed.
  - `README` and `.env.example`: install, Docker, live tests, lint and pricing variables.
- **Tests:** 104 passed, 4 skipped (live), on Python 3.14. Application-code coverage: **90%**.
- **Clean install:** fresh Python 3.11.9 venv with `requirements-dev.txt`. Dependency resolution succeeded; the first attempt failed only on a PyPI download timeout and was retried with `--timeout 90 --retries 8`. `pip check`: no broken requirements. Full test suite on Python 3.11.9: **104 passed, 4 skipped** (same as on 3.14.2). Resolved versions included streamlit 1.67.0, langgraph 1.2.24, langchain-core 1.8.4, SQLAlchemy 2.1.9, reportlab 5.1.2.

### Acceptance criteria (project brief §18)

| Criterion | Status | Evidence |
|---|---|---|
| Submit a custom research question | ✅ | UI research page, CLI `--query`; `tests/end_to_end/` |
| Six specialized agents collaborate through LangGraph | ✅ | `workflows/research_graph.py`; integration tests |
| Web research retrieves real sources | ✅ | Live run 2026-11-29: 5 real web sources (IEEE, ScienceDirect, arXiv HTML, …) via Tavily |
| Academic research retrieves real publications | ✅ | arXiv live test passed (2026-11-25) |
| Independent agents execute concurrently | ✅ | LangGraph fan-out; task events and execution timeline show overlap |
| Findings associated with source evidence | ✅ | `EvidenceRecord`, claim source IDs, evidence excerpts per source card |
| Critic can request additional research | ✅ | `test_critic_refinement_loop_*`, `test_refinement_iterations_are_persisted` |
| Refinement respects configured limits | ✅ | retry/budget guardrails in Critic + routing; tests |
| Structurally valid citations | ✅ | `CitationValidator` at write time + re-validation of stored reports |
| Unsupported claims and limitations identified | ✅ | Critic output, Findings tab, report limitations, unsupported-claim metric |
| Real agent execution progress visible | ✅ | LangGraph `tasks`/`updates` stream → Agent Activity panel |
| Retrieved sources inspectable | ✅ | Sources tab (metadata, unknowns explicit, evidence excerpts) |
| PDF, Markdown, JSON export | ✅ | `services/export_service.py`; PDF text verified with `pypdf` |
| Sessions stored in a database | ✅ | SQLite + SQLAlchemy, cascade deletes tested |
| Previous reports can be reopened | ✅ | History → Open; CLI `--show` |
| Single- vs multi-agent comparison | ✅ implemented / ⚠️ live run pending | `evaluation/`; Benchmark page; needs API keys for real results |
| Automated tests verify critical functionality | ✅ | 104 tests, 90% coverage |
| Installable from documented instructions | ✅ | clean Python 3.11.9 venv: install + 104 tests passed; Python 3.14.2 dev env: 104 passed; Docker files (not built) |
| No exposed keys, fabricated references or benchmark results | ✅ | secret scan, redaction, deterministic citation checks, demo runs labelled, methodology §9 left empty |

### Remaining work for the student
1. Add `GOOGLE_API_KEY` and `TAVILY_API_KEY` to `.env`, then run `RUN_LIVE_TESTS=1 pytest -m live`.
2. Run the live benchmark (`--dry-run` first, then `--allow-live`), do the blind human reviews, and report the results in `docs/EVALUATION_METHODOLOGY.md` §9.
3. Optionally build the Docker image on a machine with Docker (`docker compose up --build`).

---

## Post-release fix — first live run (2026-11-29)
- **Symptom:** with real API keys the Planner and Critic failed. The run was still marked *completed*, with 0 sources and an "insufficient evidence" report.
- **Root cause:** Google returns `404 NOT_FOUND` for `gemini-2.5-flash` ("no longer available to new users"). The project default and `.env.example` still used it.
- **Model choice (measured with the user's key, not guessed):** the models listed via the API were compared on the Planner's structured call.
  - `gemini-3.8-flash` timed out (504) even with a 120 s deadline.
  - `gemini-3.5-flash` worked: "OK" in 4.7 s and a structured plan in about 24 s with `thinking_level=LOW`, versus 31 s for "OK" with default thinking.
- **Fixes:**
  - Default model is now `gemini-3.5-flash`. New `LLM_THINKING_LEVEL` setting (default `low`), applied only to Gemini 3+. `LLM_TIMEOUT_SECONDS` default raised to 120.
  - Configuration errors (404 / retired model, invalid or unauthorized key) fail immediately as `ProviderConfigurationError`, with a hint to fix `LLM_MODEL` or the key. Previously they were retried and then repeated once more through the JSON fallback.
  - Deadline / timeout errors are retried at most once and no longer trigger the JSON fallback call.
  - Model replies that arrive as a list of content blocks (Gemini 3) are converted to text correctly. They were previously stringified, which corrupted the text.
  - If the Planner fails, the graph stops (`route_after_planner` → END) and the session is marked **failed** with the cause shown at the top of the results page.
  - Settings page: **Test connection** and **List available Gemini models** buttons.
  - The user's `.env`: only `LLM_MODEL`, `LLM_TIMEOUT_SECONDS` and `LLM_THINKING_LEVEL` were changed; key lines were untouched.
- **Tests:** 6 new regression tests; full suite **110 passed, 4 skipped**.
- **Live verification (quick mode):**
  - Status completed; 5 web + 5 arXiv sources; citations structurally valid; Critic 88/100 (heuristic).
  - 272 s and 14,400 tokens in total.
- **Open quality issues found in that run:**
  1. arXiv keyword search returned two off-topic papers, and the Writer cited them. Lexical (TF-IDF) similarity cannot separate them from relevant papers (0.17 vs 0.15).
  2. Web evidence extraction took 209 s because one Gemini call hit the deadline and was retried.

## Quality fixes from the live runs (2026-11-29)
- **Off-topic sources.** arXiv/Tavily keyword search returned papers that share vocabulary but study other problems, and the Writer cited them.
  - **Diagnosis:** the extraction LLM had returned insights only for some sources; the rest kept default scores (0.82). TF-IDF could not separate them either (0.17 off-topic vs 0.15 relevant).
  - **Fix (`agents/relevance.py`):** the extraction prompt now asks for one judgment per source (`is_relevant`, `relevance_score`). Sources judged off-topic (`is_relevant=false` or score < 0.4) are excluded before analysis, and the agent summary names them.
  - **Calibration:** a first, stricter wording also dropped useful background (phishing *websites* instead of phishing *emails*). The rule now keeps the same core topic in a different setting or method as background (score 0.4–0.7).
  - **Result on the stored real data:** the 2 off-topic papers were excluded and the 3 relevant or background papers kept; all 5 web pages kept.
- **Speed.** Measured extraction on the same real data:
  - `thinking_level=LOW`: 3.7–6.7 s;
  - `MINIMAL`: not faster (up to 11.2 s), so not adopted.

  The earlier 209 s web step was a transient Gemini slowdown (one call hit the deadline). The next live run reached the Writer in 64 s.
- **Quota handling.** The second live run failed at the Writer with `429 RESOURCE_EXHAUSTED`. The API reported a **free-tier limit of 20 generate-content requests per day for this model**, used up by that day's verification runs.
  - Daily-quota errors (or a server wait > 90 s) now fail immediately with the reset time and options, instead of three pointless retries.
  - Per-minute 429s wait for the server's `retryDelay`.
  - The results page explains quota failures.
- **Tests:** 3 relevance-filter tests and 2 quota tests; full suite **115 passed, 4 skipped**.
- **Implication for the benchmark:** a quick multi-agent run makes about 6–8 LLM requests. With 20 requests per day per model, the free tier allows only about 2–3 runs per model per day; the 12-question benchmark (24 runs) needs a billed key or a provider with higher limits.

## Resilience to quota exhaustion and presentation redesign (2026-11-30)
- **Bug: valid reports marked "citation issues".** The model filled `ReportSection.cited_source_ids` with citation numbers ("1") instead of source IDs. These lists are now derived deterministically from each section's inline `[n]` citations (`WriterAgent.attach_cited_sources`). The 2 affected stored sessions were re-validated; the database was backed up first.
- **Bug: quota errors reported as configuration errors.** A 429 message contained "403" inside a longer number. Status codes now match only as whole numbers, and quota/rate-limit wording is checked first. Groq's "try again in 14.9s" wording is now honoured for per-minute limits.
- **Automatic fallback LLM** (`providers/fallback_provider.py`): with `LLM_FALLBACK_PROVIDER` / `LLM_FALLBACK_MODEL` set (the user's setup: Groq `openai/gpt-oss-120b`), calls switch to the backup when the primary is out of quota, unusable or timing out. Every switch is recorded in the session's log.
- **Writer fallback:** if the Writer's LLM call fails, the report is assembled deterministically from the Analysis Agent's synthesis (subtopic syntheses, evidence-linked claims, contradictions) with valid `[n]` citations. It is clearly labelled in the limitations, so collected research is not lost.
- **Redesign for the class presentation:**
  - logo, indigo/teal palette, light theme by default;
  - hero banner and a "How do the agents collaborate?" pipeline diagram;
  - live agent cards with status accents and a progress bar;
  - stat tiles on results, and consistent page headers.
- **Tests:** 3 new resilience tests plus earlier regressions; full suite green.


## Logic audit and "why this feature exists" redesign (2026-12-01)
- **Bug: the Critic refinement loop could never add sources.** Once the source target was reached, the web/academic agents stopped collecting and the Critic saw no budget left, so a refinement round produced nothing new.
  - `ResearchConfig.source_cap` (2 × target + 2) and `source_limit(iteration)` now let each refinement round collect a few more sources, up to the cap. The academic agent's cap grows per iteration in the same way.
  - The Critic's `budget_remaining` check uses the cap.
  - New integration test: a refinement after the target is reached adds sources.
- **Gap: the "Research Methodology" section was often missing.** The Writer now inserts a deterministic methodology section (plan, queries, source counts, Critic rounds) unless the model already wrote one, in English and Turkish (`WriterAgent.with_methodology`). Unit tests cover both languages.
- **Clickable citations:** in the Report tab, `[n]` and `[1, 2]` link to the cited source's URL (`link_citations`).
- **Design for the presentation:**
  - The research page hero shows three steps (You ask → Six agents work as a team → You get a verified report).
  - Each control (depth, language, arXiv, offline search) explains what it changes.
  - Every results tab opens with a short "Why this?" note.
  - New **How it works** page: problem → answer table, the six agents with the reason each exists, the safety nets, and the SENG 481 week mapping.
- **Tests:** full suite green (see the test run in this round).

## Landing page and light/dark switch (2026-12-01)
- **Overview page is now the start page** (`ui/pages/guide.py`, styles in `ui/styles/landing.css`). It works like a product page:
  - a dark hero with an animated agent network;
  - three key numbers;
  - "Why not just ask a chatbot?";
  - a five-step pipeline band with the Critic feedback loop;
  - the six agents and the safety nets, each with its reason;
  - a "Start a new research" button that opens the New research page.
  The separate "How it works" page and its SENG 481 table were removed from the UI; the course mapping stays in `docs/COURSE_MAPPING.md`.
- **Inline SVG is stripped by Streamlit's HTML sanitizer** (DOMPurify, HTML profile), so icons and the network are embedded as `data:image/svg+xml` images with their own styles.
- **Light theme by default, dark on request** (`ui/theme.py`): a "Dark mode" toggle in the sidebar.
  - Streamlit had followed the operating system ("System"), so the app opened dark on dark-mode PCs.
  - The toggle writes the choice to Streamlit's own theme setting in the browser's localStorage and reloads once.
  - A cookie keeps the choice for the next visit.
- Scroll-reveal animations use CSS scroll-driven animations (no JavaScript); browsers without support simply show the content.

## Hero redesign and faster theme switch (2026-12-01)
- **New hero banner.** The split "text + diagram" hero was replaced by a full-width banner built on the project's own artwork (`static/hero.webp`, served with Streamlit static file serving).
  - The image already shows the six agent icons. The page puts a numbered label and a pulsing ring on each icon; the banner keeps the image's 2:1 ratio so they line up.
  - The "Start a new research" button now also sits inside the banner.
- **Theme switch moved to Settings → Appearance and made faster** (`ui/theme.py`).
  - The old sidebar toggle needed a Python rerun before the browser reloaded.
  - The new Light/Dark picker switches in the browser: it saves the choice (cookie + Streamlit's localStorage key) and reloads the page at once, so there is only one page load.
  - An invisible sync element on every page keeps Streamlit's theme equal to the saved choice and opens in light mode by default. It compares the colour on screen and reloads at most once.
- **Config fix:** a duplicate `enableStaticServing` key had made `.streamlit/config.toml` invalid (Streamlit then ignored the whole file).
- **"Meet the team" banner** (`static/team.webp`): an illustration of six robots, each at its own desk doing one agent's job, now introduces the agent cards on the Overview page. Each robot gets a numbered label (Planner … Writer), placed the same way as on the hero banner.

## Renamed to Searchentic (2026-12-14)
- The project name is now **Searchentic** in the UI, exports, prompts, docs and `calistir.bat`.
- The name is set in the Aldrich font (Google Fonts, SIL Open Font License). The font file is served from `static/fonts`, so it also works offline; the sidebar logo contains the letters as outlines.
- Internal identifiers keep the old name on purpose: the `researchai.db` database file, logger names and Docker service/volume names. Renaming the database would hide the existing research history.
- **New logo** (magnifier with an agent network): `ui/assets/logo_light.png` and `logo_dark.png`, chosen by the active theme, plus `icon_*.png` for the collapsed sidebar and `favicon.png` for the browser tab. They replace `logo.svg` and `icon.svg`.
- **Presentation and report renamed too:** `deliverables/Searchentic_Presentation.pptx` carries the new name and the logo on the title slide; the report has the new name and the logo at the top.

## Fully Turkish results (2026-12-14)
- **Problem:** with "Report language: Türkçe" only the Writer knew the language. The other agents answered in English, and the labels, agent summaries and warnings were fixed English text.
- **Agents:** `agents/language.py` adds one output-language rule to every agent prompt (and to the single-agent baseline). Evidence from foreign sources is translated; source titles, names, IDs and URLs stay original. Academic queries stay English so arXiv still finds papers.
- **All sources processed:** the search agents now send new sources to the LLM in batches of 10 within the API budget. Before, sources after the tenth kept their raw English snippet. This can add a few LLM calls to large runs, in both languages.
- **App text:** `tools/localization.py` holds the Turkish labels and translates the sentences our code writes. Data is stored in English and translated on display and export, so old sessions benefit too.
- **Limit:** if the LLM fails during extraction, the raw snippet is kept and marked "özgün dilinde alıntı (çevrilemedi)". Text an LLM wrote in English in an old session is not translated; run the question again.
- **Checks:** `tests/unit/test_language.py` and a Turkish run in `tests/end_to_end/test_ui.py`, both with mock providers.
- **Live run (2026-12-18, quick mode, 23 sources):** subtopics, evidence, analysis and report were Turkish; only source titles stayed original. Both LLM providers failed near the end, so that run used the fallback report. The Writer was then run once on the same data with Gemini and produced a Turkish report with valid citations.
- **Fixed because of that run:** `FallbackLLMProvider` crashed with an empty `AssertionError` once every provider had been skipped. Providers with a temporary failure (timeout, short rate limit) now get a second chance, and the real error is reported.

## Stop button and new question card (2026-12-18)
- **Stop research:** a run now executes in a background thread (`services/research_job.py`), and the live panel redraws every second. The button ends the run at once: no new API call starts, sources found so far are saved, and no report is written. A request already sent to a provider cannot be recalled; its answer is ignored.
- **Stored status:** a stopped session is saved as `failed` plus a fixed message, because the database only accepts four status values. The UI shows it as "Stopped". Analytics still counts it as failed.
- **Question card:** own heading, larger text box, gradient border, and the Start button inside the card; works in light and dark theme.
- **Example questions:** now an `st.menu_button`, which closes as soon as a question is chosen.
- **Overview footer:** "SENG 481 project" removed.
- **Checks:** `tests/integration/test_stop_research.py`, a UI test for the button, and a browser check with mock providers.

## Continue a stopped research (2026-12-18)
- **Button:** "Continue research" appears for unfinished multi-agent runs (stopped or failed) in the results view and on the History page.
- **How it works:** `workflows/resume.py` rebuilds the workflow state from the stored session, and the graph starts at the first unfinished agent (`route_from_start`). Finished agents are not run again. The agent that was interrupted starts its own step again.
- **Same session:** the research ID, limits, duration and API usage continue; no second history entry is made. The model chosen in Settings is used, but demo and real data are never mixed.
- **Checks:** continuing from each agent and from a second Critic round (`tests/integration/test_stop_research.py`), the UI test, and a browser check with mock providers. Not tried with real providers.

## Submission files and stop fix (2026-12-18)
- **Files:** `deliverables/Teslim/Searchentic_Final_Report.docx` (9 pages) and `Searchentic_Final_Presentation.pptx` (12 slides, no speaker notes). The copy with speaker notes is `deliverables/Searchentic_Presentation.pptx`.
- **Corrected figures:** all 13 completed live runs are now reported (quick runs 25 s to 10 min, median 3 min; 12 of 13 with valid citations), 158 tests, 91% coverage.
- **Fix:** when a run was stopped just as an agent finished, that agent's result could be lost. Queued results are now read before the run ends (`ResearchService._stream`).

## Second live Deep run (2026-12-18)
- Session 43, solid-state batteries, Deep, real providers: 359.5 s, 33 web + 15 arXiv sources, 26 API calls, citations valid, Critic 78.
- Gemini quota ran out; Groq's free tier (8,000 tokens per minute) rejected the Analysis calls of both extra rounds and the Writer call (error 413), so the report was assembled from the first analysis.
- Report and deck updated to 14 live runs: `deliverables/Teslim/*_v2.*` are the files to submit.
- Deck: two slides with real app screenshots (Deep session 28) added after slide 7; 14 slides in total. Submission copy: `deliverables/Teslim/Searchentic_Final_Presentation_v3.pptx`.

## Offline demo search is now a full demo mode (2026-12-20)
- The switch on the *New research* page replaced only the search, so the agents still used Gemini quota. It now also selects the mock LLM, like the mock provider in Settings (`ui/pages/research.py`).
- Sidebar badge: "Demo mode: no API calls". New UI test: the switch never creates a live LLM provider.

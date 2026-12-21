<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="ui/assets/logo_dark.png">
  <img src="ui/assets/logo_light.png" alt="Searchentic" width="420">
</picture>

### One question. Six AI agents. A report you can verify.

A multi-agent research assistant that plans, searches the web and scientific papers in parallel,
cross-checks the evidence and writes a cited report, where every `[n]` citation is checked by code.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-multi--agent-1C3C3C)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-LLM-4285F4?logo=googlegemini&logoColor=white)
![Tests](https://img.shields.io/badge/tests-159%20passed-2EA44F)
![Coverage](https://img.shields.io/badge/coverage-91%25-2EA44F)

*SENG 481 Generative AI course project, Team 17*

[Why](#why-searchentic) · [How it works](#how-it-works) · [Screenshots](#screenshots) · [Features](#features) · [Quick start](#quick-start) · [Results](#results-so-far) · [Docs](#documentation)

</div>

![Searchentic overview page](docs/images/overview.png)

---

## Why Searchentic?

Ask a chatbot a research question and you get one fluent answer. You cannot see where it came from,
nobody checked it, and the references may not even exist.

Searchentic works like a small research team instead. **Each agent has one job, the agents check each
other, and the final report only cites sources that were actually retrieved.**

| A single chatbot | Searchentic |
|---|---|
| One model does everything in one step | Six specialist agents, each with one job |
| Sources can be invented | Every citation points to a retrieved web page or arXiv paper |
| No one checks the answer | A Critic agent scores the research and can send it back for more searching |
| Hard to tell how the answer was built | The plan, sources, evidence, Critic rounds and agent timings are all stored and shown |

## How it works

```mermaid
flowchart LR
    Q([Your question]) --> P[1 · Planner<br/>splits the question]
    P --> W[2 · Web Research<br/>Tavily]
    P --> A[3 · Academic Research<br/>arXiv / OpenAlex]
    W --> AN[4 · Analysis<br/>synthesizes evidence]
    A --> AN
    AN --> C{5 · Critic<br/>is it enough?}
    C -- "gaps found, retries left" --> W
    C -- "gaps found, retries left" --> A
    C -- "approved or out of retries" --> WR[6 · Writer<br/>cited report]
    WR --> R([Report · PDF / Markdown / JSON])
```

1. **Planner** turns the question into subtopics and search queries.
2. **Web Research** and **Academic Research** run **in parallel**, the first on the live web, the second on scientific papers.
3. **Analysis** groups the evidence by subtopic and notes claims, gaps and contradictions.
4. **Critic** scores coverage, evidence support and source diversity. If something is missing, it starts a targeted extra round of searching, within a fixed budget.
5. **Writer** writes the report with numbered citations. Code then checks that every `[n]` matches a real, retrieved source.

## Screenshots

| Six agents at work | A report with checkable citations |
|---|---|
| ![Agent activity](docs/images/agents.png) | ![Report with citations](docs/images/report.png) |
| **Ask a question** | **Quality and citation checks** |
| ![New research page](docs/images/new_research.png) | ![Critic and citation validation](docs/images/quality.png) |

*Screenshots are from a real Deep run on AI in medical imaging (39 sources, Critic score 88/100, all citations valid).*

## Features

- **Six-agent LangGraph workflow** with a shared, typed state and a conditional Critic refinement loop.
- **Parallel retrieval:** web search and academic search run at the same time and are merged safely.
- **Citation validation by code:** stable source IDs, URL and DOI normalization, duplicate removal, and a structural check of every `[n]`.
- **Three research depths:**

  | Depth | Subtopics | Target sources | Critic refinements |
  |---|---|---|---|
  | Quick | 3 | about 5 | up to 1 |
  | Standard | 5 | about 12 | up to 2 |
  | Deep | 8 | about 25 | up to 3 |

- **English and Turkish reports,** including every result tab and Turkish-safe PDF export.
- **Live agent activity panel,** with a Stop button. A stopped run can be continued later from the first unfinished agent.
- **History and analytics** stored in SQLite: sessions, sources, evidence, Critic rounds, agent timings and token usage.
- **Exports** to PDF, Markdown and JSON.
- **Budget guardrails:** a maximum number of API calls and tokens per run, plus automatic fallback to a second LLM provider (Groq) when Gemini is rate-limited.
- **Course-style NLP checks:** TF-IDF and cosine similarity written from scratch, used for near-duplicate sources and subtopic coverage. See [Course Mapping](docs/COURSE_MAPPING.md).
- **Benchmark module:** a single agent with the same tools (System A) against the six-agent system (System B) on 12 questions from 8 domains, with blind human review. See [Evaluation Methodology](docs/EVALUATION_METHODOLOGY.md).

## Quick start

You need **Python 3.11 or newer**.

**Windows, one click:** double-click `calistir.bat`. It creates the virtual environment, installs the
packages, creates `.env` and opens the app at http://localhost:8501.

**Any system:**

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # macOS / Linux: cp .env.example .env
streamlit run app.py              # http://localhost:8501
```

### API keys

Put your keys in `.env`. This file is ignored by Git and never leaves your computer.

| Key | Needed for | Where to get it |
|---|---|---|
| `GOOGLE_API_KEY` | Gemini, the main LLM | [Google AI Studio](https://aistudio.google.com) |
| `TAVILY_API_KEY` | Web search | [tavily.com](https://tavily.com) |
| `GROQ_API_KEY` | Optional backup LLM | [console.groq.com](https://console.groq.com) |

arXiv and OpenAlex need no key.

> **No keys? Use demo mode.** Switch on **Offline demo search** on the *New research* page, or choose
> the `mock` provider in *Settings*. The whole run then uses built-in sample data and makes **no API
> calls**. Demo results are synthetic and clearly labelled; they are not real research.

> **Free tier limits.** A free Gemini key allows only a few requests per minute and about 20 per day
> per model. A Quick run uses roughly 5 to 10 requests, so plan your test runs.

### Docker (optional)

```bash
docker compose up --build         # http://localhost:8501
```

The container reads keys from `.env` at runtime, runs as a non-root user and publishes the port on `127.0.0.1` only.

## Command line

```bash
# Demo run without any API keys (synthetic results)
python main.py --query "Solid-state battery manufacturing bottlenecks" --provider mock --depth quick

# Live run with a Turkish report, exported as PDF and Markdown
python main.py --query "Yapay zeka destekli siber güvenlik" --depth standard --language tr --export pdf md

# Research history
python main.py --history                      # list stored sessions
python main.py --show <research_id>           # print a stored report
python main.py --export-id <research_id> --export json
```

## Results so far

- **14 live runs** with real providers: Quick runs took 25 s to 10 min (median about 3 min); 13 of the 14 runs produced reports with valid citations.
- **Two live Deep runs** with 39 and 48 sources. We checked their 87 links: 75 opened and all 29 arXiv references were real papers; the rest were blocked sites, connection errors and one missing page. In one of the two reports, four statements did not match their cited source, which is why the sources should always be opened.
- **159 automated tests pass** (4 live tests are skipped by default), with 91% code coverage.
- **Not done yet:** the full live benchmark (System A vs B). It needs about 24 runs, more than the free Gemini quota allows, so no benchmark results are reported. See [Evaluation Methodology](docs/EVALUATION_METHODOLOGY.md).

## Project structure

```text
agents/        the six agents and the single-agent baseline
workflows/     LangGraph graphs, routing and resume logic
tools/         web and arXiv search, source registry, citation validator, TF-IDF similarity
providers/     Gemini, Groq, OpenAI, Ollama and mock LLM providers, with fallback
services/      research runs in the background, reports and exports
database/      SQLAlchemy models and repositories (SQLite)
ui/            Streamlit pages and components
evaluation/    benchmark runner, metrics and the 12 benchmark questions
prompts/       one prompt file per agent
tests/         unit, integration and end-to-end tests (all offline by default)
docs/          architecture, agent design, database, evaluation and demo guide
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest                      # offline: every external API is mocked
pytest --cov=.              # with coverage
ruff check .                # static analysis
```

Live tests call the real APIs and use your quota: `RUN_LIVE_TESTS=1 pytest -m live`.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Agent Design](docs/AGENT_DESIGN.md)
- [Database Design](docs/DATABASE_DESIGN.md)
- [Evaluation Methodology](docs/EVALUATION_METHODOLOGY.md)
- [Demo Guide](docs/DEMO_GUIDE.md)
- [Course Mapping (SENG 481)](docs/COURSE_MAPPING.md)
- [Project Plan](docs/PROJECT_PLAN.md) and [Development Progress](docs/DEVELOPMENT_PROGRESS.md)

## Responsible use

- Reports are a starting point, not a final answer. Open the cited sources before you rely on a claim.
- The Critic's scores are heuristic. The citation check proves that each `[n]` points to a retrieved source, not that the source says exactly what the sentence claims.
- API keys are only read from `.env` and are redacted from logs and exports.

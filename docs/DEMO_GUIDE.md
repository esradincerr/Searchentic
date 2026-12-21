# Academic Demonstration Guide — Searchentic

## 1. Prerequisites
- Python 3.11+ (full test suite verified on Python 3.11.9 and 3.14.2).
- `pip install -r requirements.txt`.
- For a **live** demo: `.env` with `GOOGLE_API_KEY` (Gemini) and `TAVILY_API_KEY`. arXiv and OpenAlex need no keys.
- Without keys the app starts in **demo mode** (mock LLM + mock search). It is clearly labelled everywhere and its results are synthetic.

## 2. Start the dashboard

```bash
streamlit run app.py
```

The app opens at http://localhost:8501 and binds to localhost only (see `.streamlit/config.toml`).
Light and dark themes follow the browser setting and can be switched from Streamlit's ⋮ → Settings menu.

## 3. Demo flow (about 10 minutes)

1. **Settings** (*Configuration → Settings*): show which credentials are configured (values are never displayed), pick the LLM provider/model, default depth and language, and academic preferences.
2. **New research**: enter a question (or pick one from *Example questions*), choose depth and report language, open *Advanced configuration* to show the mode budgets.
3. **Agent activity**: press *Start research*. The six agent cards update from real LangGraph task events: Web and Academic research run in parallel, and the iteration counter increases when the Critic requests refinement. The execution log lists every event with timestamps.
4. **Results tabs**:
   - *Report*: the generated report with `[n]` citations and references.
   - *Findings*: executive summary, key findings, contradictions, limitations, unresolved Critic issues.
   - *Sources*: expandable source cards (URL, type, date, author or "unknown", relevance, evidence excerpts). Academic cards show access level (abstract only) and preprint status.
   - *Quality*: heuristic Critic scores vs. deterministic citation validation, plus the Week 6 TF-IDF lexical coverage chart.
   - *Agents*: per-agent telemetry and the execution timeline (parallel fan-out is visible).
   - *Export*: PDF, Markdown and JSON downloads.
5. **History**: search past sessions, reopen one, download its exports, delete it (with confirmation).
6. **Analytics**: sessions, execution time, web vs. academic sources, agent durations, refinement counts, and tokens. Cost appears only when pricing is configured.
7. **Benchmark (Phase 6)**: single-agent vs. multi-agent comparison (to be added).

## 4. CLI alternative

```bash
python main.py --query "Yapay zeka destekli siber güvenlik" --provider mock --language tr --export pdf
python main.py --history
```

## 5. Talking points
- Genuine multi-agent collaboration: separate prompts, schemas and tools per agent, a shared typed state, parallel branches, and a Critic-driven loop with hard retry/budget limits.
- Citations are validated deterministically against the stored source registry, not by asking the LLM.
- Retrieved web content is wrapped as untrusted data, and the prompts tell agents to ignore instructions inside it.
- Course connections are listed in [COURSE_MAPPING.md](COURSE_MAPPING.md).

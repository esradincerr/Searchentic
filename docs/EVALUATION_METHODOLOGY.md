# Evaluation Methodology — Searchentic

## 1. Objective

Measure whether splitting research into six specialized agents (System B) changes report quality
and cost compared with one agent that has the same tools (System A). The hypothesis is tested,
not assumed: the benchmark reports whatever the runs produce, including results where System A
is better or where there is no detectable difference.

| | System A — single agent | System B — multi-agent |
|---|---|---|
| Implementation | `agents/single_agent.py`, `workflows/single_agent_graph.py` | `workflows/research_graph.py` |
| Roles | one agent, one system prompt (`prompts/single_agent.txt`) | Planner, Web, Academic, Analysis, Critic, Writer |
| Steps | plan → search (sequential) → write | plan → web ∥ academic → analysis → critic (↺ refine) → write |
| Evidence extraction | first 400 characters of each result (no LLM) | LLM extraction per source batch |
| Quality control | none | Critic with bounded refinement loop |

## 2. Controlled conditions

For every question, both systems share:

1. the **same LLM provider and model** (one `--provider/--model` for the whole run);
2. the **same search clients** (Tavily web search, arXiv; OpenAlex if enabled);
3. the **same `ResearchConfig` limits** from the depth profile: max subtopics, web/academic queries, target sources, API-call budget and token budget;
4. the **same source registry, deduplication and citation validator**;
5. the **same metric code** (`evaluation/metrics.py`).

**Counterbalancing:** the system that runs first alternates per question, so slow drift
(rate limits, newly indexed pages) does not systematically favour one system.

## 3. Benchmark dataset

`evaluation/benchmark_questions.json`: 12 questions across 8 domains:

- artificial intelligence
- computer engineering
- cybersecurity (×2)
- renewable energy (×2)
- robotics
- autonomous systems (×2)
- healthcare technology (×2)
- software engineering

Each question has:

- **`expected_subtopics`** (≥ 3): used by the automatic topic-coverage metric.
- **`evaluation_criteria`** (≥ 3): a checklist for human review and the optional LLM judge. Criteria describe what a good answer should address (e.g. "Names relevant safety standards such as ISO 26262, ISO 21448 / SOTIF, UL 4600"). They do not prescribe exact numbers.

## 4. Metrics and provenance

Every metric carries one of four provenance labels, and they are never mixed in one score.

| Metric | Provenance | Definition | Better |
|---|---|---|---|
| Citation validity | deterministic | **Precision**: inline `[n]` citations whose number exists in the bibliography *and* points to a stored source with the same URL ÷ all inline citations. Undefined (n/a) if the report cites nothing. | higher |
| Source diversity | deterministic | Normalized Shannon entropy of source domains, `H(domains) / ln(N)`. 1 = every source from a different domain; 0 = one domain. | higher |
| Execution time, API calls, tokens | deterministic | Measured wall-clock time; LLM + search calls; provider-reported tokens (n/a when not reported). | lower |
| Estimated cost | deterministic | Only when `LLM_*_COST_PER_MILLION_TOKENS` are configured; otherwise n/a. | lower |
| Topic coverage | automatic_lexical | **Recall**: expected subtopics whose best TF-IDF cosine against any report paragraph ≥ 0.15 ÷ expected subtopics. | higher |
| Evidence support | automatic_lexical | Cited claim sentences whose TF-IDF cosine with the cited sources' text ≥ 0.10 ÷ cited claim sentences. | higher |
| Unsupported claim rate | automatic_lexical | Claim sentences (≥ 8 words, outside limitations/methodology) with no valid citation *or* no lexical support ÷ all claim sentences. | lower |
| LLM judge scores | llm_judge | Optional (`--llm-judge`): 1–5 grounding, completeness, clarity, plus criteria met. Same model family as the systems → self-preference bias; reported separately. | higher |
| Human review | human | 1–5 grounding, completeness, clarity, citation accuracy, plus the criteria checklist, entered on the Benchmark page. | higher |

**Lexical metrics measure word overlap, not truth.** A sentence can share words with its source
and still misstate it, and a correct paraphrase can score low. These metrics are cheap,
reproducible screening signals. Conclusions about report quality should rest on human review.

Failed runs are counted (`failed_runs`), not dropped. A run without a report gets coverage 0.
Metrics that are undefined for a run (e.g. citation validity with no citations) are reported as
`n/a` and excluded from that metric's mean, and the count of undefined values is shown.

## 5. Statistical comparison (`evaluation/comparison.py`)

- Per system: mean, standard deviation, *n*, number of undefined values.
- Paired per question: System B − System A difference, and win / tie / loss counts for System B. These respect the metric's direction (e.g. fewer unsupported claims is better).
- **Exact two-sided sign test** on the non-tied pairs (binomial, p = 0.5).

With 12 questions the test has low power. A large p-value is *not* evidence that the systems are
equal, and the report says so. No other significance tests are claimed.

## 6. Human review protocol

1. Open *Evaluation → Benchmark → Blind human review*.
2. For each question, the two reports are shown as **Report 1 / Report 2** in an order randomized per question (stable across visits). The system name is hidden, and the multi-agent "Critic note (heuristic)" label is neutralized in this view so it does not reveal the system.
3. Tick each satisfied criterion, give 1–5 scores, add notes, save. Reviews are stored per result (`evaluation_results.human_review`) and appear in the comparison tables.
4. Ideally two reviewers score independently. Disagreements are discussed and noted rather than averaged away.

## 7. Running the benchmark

```bash
# 1) Offline pipeline check (mock LLM + mock search, free; results are NOT findings)
python -m evaluation.benchmark_runner --provider mock --limit 3

# 2) Inspect the plan and worst-case API budget of a live run
python -m evaluation.benchmark_runner --provider gemini --dry-run

# 3) Live run: needs keys and explicit authorization (refused without --allow-live)
python -m evaluation.benchmark_runner --provider gemini --allow-live [--llm-judge] [--questions Q01,Q03]
```

Outputs go to `reports/benchmarks/<run_id>/`:

- `results.json`: manifest, summary and every record.
- `comparison.md`: tables.
- `comparison.html`: charts. Plotly is loaded from its CDN.

Results are also stored in the database, so the Benchmark page can show them and collect human reviews.

## 8. Threats to validity

- **Mock runs are not evidence.** Both systems share canned LLM outputs, so quality metrics are nearly identical by construction. Demo runs are flagged everywhere.
- **Lexical metrics** reward vocabulary overlap; the thresholds (0.15 / 0.10 / 8 words) are heuristics fixed before running live benchmarks.
- **Search non-determinism:** live web results change over time. Counterbalancing reduces but does not remove this.
- **Unequal LLM effort is part of the design:** System B makes more LLM calls within the same budget caps. Token and API-call metrics make this cost visible.
- **LLM judge bias:** the judge shares the model family with both systems and may prefer its own style.
- **Small sample:** 12 questions; per-domain conclusions are not supported.

## 9. Results

No live benchmark has been run yet, because no API keys are configured. This section stays empty
until a real run (`--allow-live`) is completed. Mock runs must not be reported here.

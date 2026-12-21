# Course Mapping — SENG 481 Introduction to Generative AI

This document maps Searchentic's components to the SENG 481 lecture topics they build on.
It is meant to help graders and readers see where course concepts are applied in the project.

| Lecture | Topic | Where it appears in Searchentic |
|---|---|---|
| Week 1 | What is GenAI, supervised learning, training models | Project motivation; LLM providers (`providers/`) wrap pretrained generative models instead of training new ones. |
| Week 2 | Softmax, cross-entropy, maximum likelihood (entropy) | Background for how an LLM turns logits into next-token probabilities (see Week 9). `llm_temperature` in `config.py` rescales those logits before sampling; the default of 0.2 keeps outputs focused. The benchmark's **source diversity** metric is the normalized Shannon entropy of source domains, the same entropy that underlies cross-entropy (`evaluation/metrics.py`). |
| Week 4 | PyTorch `nn.Module`: `__init__` defines layers, `forward` runs them in order; training-loop prints | Every agent follows the same shape: `__init__` sets up the LLM and tools, `run()` executes numbered steps in order (`agents/base_agent.py`). The CLI prints research progress like a training loop (`========== Iteration 1 ==========`, `main.py`). |
| Week 5 | Inference & validation, accuracy / precision / recall, overfitting | The Critic Agent validates research before the Writer runs, like validation before deployment. The Phase 6 benchmark (`evaluation/metrics.py`) uses **precision** (citation validity = valid citations / all citations) and **recall** (topic coverage = covered expected subtopics / all expected subtopics), and keeps human review separate from automatic scores, like keeping a validation set separate from training. |
| Week 6 | Tokenize → normalize → stop words → base form; Bag of Words / TF-IDF; Euclidean distance vs cosine similarity; word embeddings | `tools/text_similarity.py` implements the lecture pipeline from scratch (`tf = count/len`, `idf = log(N/df)`, cosine and Euclidean). It powers near-duplicate source detection and lexical subtopic-coverage signals in `tools/source_validator.py`, which are passed to the Critic Agent. `tests/unit/test_text_similarity.py` reproduces the lecture's worked example (idf(cat) = 0.176, tf-idf(mat) = 0.080). |
| Week 9 | Tokenization, embeddings, transformer architecture, attention, next-token prediction | All six agents run on transformer LLMs (Gemini by default). Token usage (prompt / completion tokens) is tracked per agent and per session (`ApiUsageStats`) and shown in analytics. Context-window limits are the reason each agent receives only bounded, truncated source excerpts. |

## Why lexical similarity and not only the LLM?

Week 6 shows that cosine similarity on TF-IDF vectors compares documents by *word proportions*
and is not affected by document length. Searchentic uses it as a **deterministic, offline, free**
check that does not depend on the LLM:

* **Near-duplicate sources:** two different URLs whose text has cosine ≥ 0.9 (e.g. syndicated
  press releases) are reported to the Critic, which should not count them as independent evidence.
  They are not merged automatically, because distinct URLs can still be distinct sources.
* **Lexical subtopic coverage:** for each planned subtopic, the best cosine similarity against the
  collected evidence. A subtopic with no word overlap is flagged as possibly uncovered.

Limitation (also from Week 6): TF-IDF only measures word overlap. Synonyms and paraphrases score
low ("cost" vs "price"), which is what word embeddings solve. The Critic Agent therefore treats
these numbers as signals, not verdicts.

"""Shared topical-relevance rule for the Web and Academic Research agents.

Keyword search (Tavily, arXiv) can return results that share vocabulary with the
question but study a different problem (e.g. a paper on the energy use of language
models for a question about phishing detection). Word-overlap scores cannot tell
these apart, so the extraction LLM judges relevance for every source, and sources
judged off-topic are excluded before they reach the Analyst and the Writer.
"""

from __future__ import annotations

from typing import Protocol

# Sources below this LLM-judged relevance (or marked is_relevant=false) are excluded
RELEVANCE_THRESHOLD = 0.4

# Sources sent to the extraction LLM per call
EXTRACTION_BATCH_SIZE = 10

RELEVANCE_INSTRUCTIONS = (
    "Return exactly one insight for EVERY source_id listed below.\n"
    "For each source, judge its topical relevance to the research question. Set is_relevant=false "
    "and relevance_score below 0.4 ONLY when the source is about a different topic altogether, "
    "i.e. it would not help answer the question even as background (sharing general vocabulary or "
    "the same broad field is not enough). Sources on the same core topic in a different setting, "
    "platform or with different methods are relevant background: keep them with a moderate "
    "relevance_score (0.4-0.7). For an off-topic source, write one short sentence explaining why.\n"
)


class _JudgedInsight(Protocol):
    is_relevant: bool
    relevance_score: float


def is_off_topic(insight: _JudgedInsight) -> bool:
    """True when the extraction LLM judged the source irrelevant to the research question."""
    return (not insight.is_relevant) or insight.relevance_score < RELEVANCE_THRESHOLD


def exclusion_note(titles: list[str]) -> str:
    """Short, human-readable summary of excluded sources for agent telemetry."""
    if not titles:
        return ""
    shown = "; ".join(f"'{t[:60]}'" for t in titles[:5])
    more = f" and {len(titles) - 5} more" if len(titles) > 5 else ""
    return f" Excluded {len(titles)} off-topic source(s): {shown}{more}."

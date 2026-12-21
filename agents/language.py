"""Output-language rule shared by all agents.

Every agent writes text the user sees later (subtopics, evidence, critique, report), so the
selected report language is given to each of them, not only to the Writer. Search queries are
the exception: most sources, and arXiv in particular, are indexed in English.
"""

from __future__ import annotations

from config import SUPPORTED_LANGUAGES
from models.research import ResearchConfig


def language_rule(config: ResearchConfig) -> str:
    """Instruction appended to the end of every agent prompt."""
    code = config.language.value
    name = SUPPORTED_LANGUAGES.get(code, "English")
    return (
        f"\n\nOUTPUT LANGUAGE: {name} ({code}). Write EVERY free-text value of your answer in {name}: "
        "titles, section headings, subtopics, objectives, evidence, findings, claims, gaps, notes, "
        "rationale and recommendations. This holds even when the research question or the sources are in "
        f"another language: translate what the sources say into {name} faithfully, without adding facts.\n"
        "Keep unchanged: JSON keys, source_ids, category/enum values, [n] citation numbers, URLs, numbers, "
        "and proper names (people, products, datasets, paper titles).\n"
        "Exception - search queries only: write academic search queries in English, and web search queries "
        "in the language most likely to find good sources (include English ones)."
    )

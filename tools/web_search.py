"""Web search clients (Tavily + Mock), backoff handling, and prompt-injection sanitization."""

from __future__ import annotations

import logging
import random
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Callable
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from models.source import SourceType

logger = logging.getLogger("researchai.tools.web_search")

# Patterns commonly used in indirect prompt injection payloads inside scraped web text
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior|above)\s+instructions?"),
    re.compile(r"(?i)disregard\s+(all\s+)?(previous|prior|system)\s+instructions?"),
    re.compile(r"(?i)you\s+are\s+now\s+(a|an|in)\s+"),
    re.compile(r"(?i)<\s*/?\s*(system|assistant|developer|tool_call|function_call)\s*>"),
    re.compile(r"(?i)<\|im_(start|end)\|>"),
    re.compile(r"(?i)^\s*(system|developer|assistant)\s*:\s*"),
)


class WebSearchError(Exception):
    """Base exception for web search failures."""


class WebSearchConfigurationError(WebSearchError):
    """Raised when required web search credentials are missing."""


class WebSearchRateLimitError(WebSearchError):
    """Raised when the search provider rejects requests due to rate limits."""


class WebSearchTimeoutError(WebSearchError):
    """Raised when a search request times out."""


class RawWebResult(BaseModel):
    """Raw normalized search hit before registration in SourceRegistry."""

    title: str
    url: str
    content: str = ""
    raw_content: str | None = None
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    published_date: str | None = None
    author: str | None = None
    source_type: SourceType = SourceType.WEB


def sanitize_untrusted_text(text: str | None, max_length: int = 4000) -> str:
    """Neutralize potential prompt-injection directives and bound external text length."""
    if not text:
        return ""
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        neutralized = stripped
        for pattern in _INJECTION_PATTERNS:
            neutralized = pattern.sub("[FILTERED_DIRECTIVE]", neutralized)
        cleaned_lines.append(neutralized)
    joined = "\n".join(cleaned_lines)
    if len(joined) > max_length:
        return joined[:max_length].rstrip() + "..."
    return joined


_BOUNDARY_TAG = re.compile(r"<\s*/?\s*untrusted_source\b[^>]*>?", re.IGNORECASE)


def _neutralize_boundaries(text: str) -> str:
    """Stop external text from opening or closing the untrusted-data boundary tag itself."""
    return _BOUNDARY_TAG.sub("[FILTERED_TAG]", text)


def wrap_untrusted_content(source_id: str, title: str, url: str, content: str) -> str:
    """Wrap sanitized external content in explicit untrusted-data boundaries for LLM prompts."""
    safe_title = _neutralize_boundaries(sanitize_untrusted_text(title, max_length=300))
    safe_body = _neutralize_boundaries(sanitize_untrusted_text(content, max_length=2500))
    # Attribute values must not be able to close the tag or inject new attributes
    safe_url = url.replace('"', "%22").replace("<", "%3C").replace(">", "%3E")
    safe_id = re.sub(r"[^A-Za-z0-9_.-]", "", source_id)
    return (
        f'<untrusted_source id="{safe_id}" url="{safe_url}">\n'
        f"Title: {safe_title}\n"
        f"Content:\n{safe_body}\n"
        "</untrusted_source>"
    )


def infer_source_type(url: str) -> SourceType:
    """Infer a conservative SourceType from the URL domain."""
    host = urlparse(url).netloc.lower()
    if host.endswith(".gov") or ".gov." in host:
        return SourceType.GOVERNMENT
    if host.endswith(".edu") or ".ac." in host or "arxiv.org" in host or "semanticscholar.org" in host:
        return SourceType.ACADEMIC_WEB
    if any(token in host for token in ("docs.", "readthedocs", "github.com", "developer.")):
        return SourceType.DOCUMENTATION
    if any(token in host for token in ("reuters.com", "apnews.com", "bbc.", "nytimes.com", "nature.com/articles")):
        return SourceType.NEWS
    return SourceType.WEB


class BaseWebSearchClient(ABC):
    """Abstract web search interface supporting dependency injection and testing."""

    @abstractmethod
    def search(
        self,
        query: str,
        max_results: int = 5,
        search_depth: str = "basic",
    ) -> list[RawWebResult]:
        """Execute a web search query and return normalized results."""


class TavilyWebSearchClient(BaseWebSearchClient):
    """Tavily Search API wrapper with timeout and exponential backoff."""

    def __init__(
        self,
        api_key: str | None,
        timeout_seconds: int = 30,
        max_retries: int = 3,
    ) -> None:
        self._api_key = api_key.strip() if api_key else None
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._client: Any = None

    def _get_client(self) -> Any:
        if not self._api_key:
            raise WebSearchConfigurationError(
                "Tavily API key is not configured. Set TAVILY_API_KEY in .env."
            )
        if self._client is None:
            from tavily import TavilyClient

            self._client = TavilyClient(api_key=self._api_key)
        return self._client

    def _call_with_backoff(self, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        attempt = 0
        while True:
            try:
                return fn()
            except WebSearchConfigurationError:
                raise
            except Exception as exc:
                msg = str(exc).lower()
                is_rate_limit = any(tok in msg for tok in ("429", "rate limit", "quota", "too many requests"))
                is_timeout = any(tok in msg for tok in ("timeout", "timed out"))
                is_transient = is_rate_limit or is_timeout or any(
                    tok in msg for tok in ("500", "502", "503", "504", "connection")
                )
                if not is_transient or attempt >= self._max_retries:
                    if is_rate_limit:
                        raise WebSearchRateLimitError(f"Tavily rate limit exceeded: {exc}") from exc
                    if is_timeout:
                        raise WebSearchTimeoutError(f"Tavily search timed out: {exc}") from exc
                    raise WebSearchError(f"Tavily search failed: {exc}") from exc

                delay = min(12.0, (2**attempt) + random.uniform(0.05, 0.25))
                logger.warning(
                    "Transient Tavily error on attempt %d/%d; retrying in %.2fs",
                    attempt + 1,
                    self._max_retries,
                    delay,
                )
                time.sleep(delay)
                attempt += 1

    def search(
        self,
        query: str,
        max_results: int = 5,
        search_depth: str = "basic",
    ) -> list[RawWebResult]:
        client = self._get_client()
        depth = search_depth if search_depth in {"basic", "advanced"} else "basic"
        response = self._call_with_backoff(
            lambda: client.search(
                query=query,
                max_results=max_results,
                search_depth=depth,
                include_answer=False,
                include_raw_content=False,
            )
        )

        raw_results: list[RawWebResult] = []
        for item in response.get("results", []) or []:
            url = (item.get("url") or "").strip()
            title = (item.get("title") or "").strip()
            if not url or not title:
                continue
            raw_score = item.get("score")
            try:
                score = max(0.0, min(1.0, float(raw_score))) if raw_score is not None else 0.0
            except (TypeError, ValueError):
                score = 0.0

            pub_date = item.get("published_date")
            author = item.get("author")
            raw_results.append(
                RawWebResult(
                    title=sanitize_untrusted_text(title, max_length=300),
                    url=url,
                    content=sanitize_untrusted_text(item.get("content") or "", max_length=3500),
                    raw_content=sanitize_untrusted_text(item.get("raw_content"), max_length=5000)
                    if item.get("raw_content")
                    else None,
                    score=score,
                    published_date=str(pub_date).strip() if pub_date else None,
                    author=str(author).strip() if author else None,
                    source_type=infer_source_type(url),
                )
            )
        return raw_results


class MockWebSearchClient(BaseWebSearchClient):
    """Deterministic offline web search client for tests and API-key-free demos."""

    def __init__(
        self,
        canned_results: list[RawWebResult] | None = None,
        error_to_raise: Exception | None = None,
    ) -> None:
        self._canned_results = canned_results
        self._error_to_raise = error_to_raise
        self.queries_executed: list[str] = []

    def search(
        self,
        query: str,
        max_results: int = 5,
        search_depth: str = "basic",
    ) -> list[RawWebResult]:
        self.queries_executed.append(query)
        if self._error_to_raise is not None:
            raise self._error_to_raise
        if self._canned_results is not None:
            return [
                item.model_copy(
                    update={
                        "title": sanitize_untrusted_text(item.title, max_length=300),
                        "content": sanitize_untrusted_text(item.content, max_length=3500),
                    }
                )
                for item in self._canned_results[:max_results]
            ]

        slug = re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-")[:48] or "research-topic"
        defaults = [
            RawWebResult(
                title=f"Technical Overview: {query[:60]}",
                url=f"https://docs.research-example.org/{slug}/overview",
                content=(
                    f"Detailed technical analysis covering {query}. Industry benchmarks report "
                    "measurable efficiency gains alongside deployment constraints."
                ),
                score=0.91,
                published_date="2025-09-15",
                author="Editorial Research Group",
                source_type=SourceType.DOCUMENTATION,
            ),
            RawWebResult(
                title=f"Policy & Industry Adoption Report on {query[:50]}",
                url=f"https://standards.example.gov/reports/{slug}",
                content=(
                    f"Government and standards-body assessment of {query}, noting compliance "
                    "requirements, cost trade-offs, and remaining scalability gaps."
                ),
                score=0.86,
                published_date="2025-11-02",
                author=None,
                source_type=SourceType.GOVERNMENT,
            ),
        ]
        return defaults[:max_results]

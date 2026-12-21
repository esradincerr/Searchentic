"""Academic publication search clients (arXiv, optional OpenAlex, and Mock)."""

from __future__ import annotations

import logging
import random
import re
import zlib
import time
from abc import ABC, abstractmethod
from typing import Any, Callable

import httpx
from pydantic import BaseModel, Field

from models.source import AccessLevel, normalize_doi
from tools.web_search import sanitize_untrusted_text

logger = logging.getLogger("researchai.tools.academic_search")


class AcademicSearchError(Exception):
    """Base exception for academic search provider failures."""


class AcademicSearchRateLimitError(AcademicSearchError):
    """Raised when an academic search API rate-limits requests."""


class AcademicSearchTimeoutError(AcademicSearchError):
    """Raised when an academic search request times out."""


class RawAcademicResult(BaseModel):
    """Raw academic publication hit before registration in SourceRegistry."""

    paper_title: str
    authors: list[str] = Field(default_factory=list)
    publication_year: int | None = None
    abstract: str = ""
    doi: str | None = None
    paper_url: str
    pdf_url: str | None = None
    access_level: AccessLevel = AccessLevel.ABSTRACT
    provider: str = "arxiv"
    venue: str | None = None
    is_preprint: bool = True
    relevance_score: float = Field(default=0.75, ge=0.0, le=1.0)


class BaseAcademicSearchClient(ABC):
    """Abstract academic search provider interface."""

    provider_name: str = "base"

    @abstractmethod
    def search(self, query: str, max_results: int = 5) -> list[RawAcademicResult]:
        """Search for academic publications matching the query."""


class ArxivSearchClient(BaseAcademicSearchClient):
    """Academic publication search via the official arXiv API."""

    provider_name = "arxiv"

    def __init__(self, delay_seconds: float = 1.0, max_retries: int = 2) -> None:
        self._delay_seconds = delay_seconds
        self._max_retries = max_retries

    def search(self, query: str, max_results: int = 5) -> list[RawAcademicResult]:
        import arxiv

        client = arxiv.Client(
            page_size=max(1, min(max_results, 25)),
            delay_seconds=self._delay_seconds,
            num_retries=self._max_retries,
        )
        search_req = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )

        results: list[RawAcademicResult] = []
        try:
            for item in client.results(search_req):
                paper_url = (getattr(item, "entry_id", "") or "").strip()
                title = sanitize_untrusted_text(getattr(item, "title", ""), max_length=350)
                if not paper_url or not title:
                    continue
                authors = [
                    sanitize_untrusted_text(getattr(a, "name", str(a)), max_length=120)
                    for a in (getattr(item, "authors", None) or [])
                ]
                published_dt = getattr(item, "published", None)
                pub_year = published_dt.year if published_dt and published_dt.year > 1800 else None
                journal_ref = getattr(item, "journal_ref", None)
                doi = normalize_doi(getattr(item, "doi", None))
                pdf_url = getattr(item, "pdf_url", None)
                abstract = sanitize_untrusted_text(getattr(item, "summary", ""), max_length=3500)

                results.append(
                    RawAcademicResult(
                        paper_title=title,
                        authors=[a for a in authors if a],
                        publication_year=pub_year,
                        abstract=abstract,
                        doi=doi,
                        paper_url=paper_url,
                        pdf_url=pdf_url.strip() if isinstance(pdf_url, str) and pdf_url.strip() else None,
                        access_level=AccessLevel.ABSTRACT,
                        provider="arxiv",
                        venue=journal_ref.strip() if isinstance(journal_ref, str) and journal_ref.strip() else None,
                        is_preprint=not bool(journal_ref and str(journal_ref).strip()),
                        relevance_score=0.82,
                    )
                )
        except Exception as exc:
            msg = str(exc).lower()
            if "429" in msg or "rate" in msg:
                raise AcademicSearchRateLimitError(f"arXiv rate limit error: {exc}") from exc
            if "timeout" in msg or "timed out" in msg:
                raise AcademicSearchTimeoutError(f"arXiv timeout: {exc}") from exc
            raise AcademicSearchError(f"arXiv search failed: {exc}") from exc

        return results


def reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Reconstruct plain abstract text from an OpenAlex abstract_inverted_index."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    positioned: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        if isinstance(positions, list):
            for pos in positions:
                positioned.append((int(pos), str(word)))
    positioned.sort(key=lambda pair: pair[0])
    return " ".join(word for _, word in positioned)


class OpenAlexSearchClient(BaseAcademicSearchClient):
    """Optional academic publication search via OpenAlex Works REST API."""

    provider_name = "openalex"
    BASE_URL = "https://api.openalex.org/works"

    def __init__(
        self,
        email: str | None = None,
        timeout_seconds: int = 20,
        max_retries: int = 2,
    ) -> None:
        self._email = email.strip() if email else None
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries

    def _request_with_backoff(self, fn: Callable[[], httpx.Response]) -> httpx.Response:
        attempt = 0
        while True:
            try:
                response = fn()
                if response.status_code == 429:
                    raise AcademicSearchRateLimitError("OpenAlex HTTP 429 rate limit")
                response.raise_for_status()
                return response
            except Exception as exc:
                msg = str(exc).lower()
                is_transient = any(
                    tok in msg for tok in ("429", "timeout", "timed out", "500", "502", "503", "504")
                )
                if not is_transient or attempt >= self._max_retries:
                    if isinstance(exc, AcademicSearchRateLimitError):
                        raise
                    if "timeout" in msg or "timed out" in msg:
                        raise AcademicSearchTimeoutError(f"OpenAlex request timed out: {exc}") from exc
                    raise AcademicSearchError(f"OpenAlex search failed: {exc}") from exc
                delay = min(8.0, (2**attempt) + random.uniform(0.05, 0.25))
                time.sleep(delay)
                attempt += 1

    def search(self, query: str, max_results: int = 5) -> list[RawAcademicResult]:
        params: dict[str, Any] = {
            "search": query,
            "per-page": max(1, min(max_results, 25)),
        }
        if self._email:
            params["mailto"] = self._email

        response = self._request_with_backoff(
            lambda: httpx.get(self.BASE_URL, params=params, timeout=self._timeout_seconds)
        )
        payload = response.json()

        results: list[RawAcademicResult] = []
        for work in payload.get("results", []) or []:
            title = sanitize_untrusted_text(work.get("title") or "", max_length=350)
            paper_url = (work.get("id") or "").strip()
            doi = normalize_doi(work.get("doi"))
            if not paper_url and doi:
                paper_url = f"https://doi.org/{doi}"
            if not title or not paper_url:
                continue

            authors: list[str] = []
            for authorship in work.get("authorships", []) or []:
                author_name = ((authorship.get("author") or {}).get("display_name") or "").strip()
                if author_name:
                    authors.append(sanitize_untrusted_text(author_name, max_length=120))

            abstract = sanitize_untrusted_text(
                reconstruct_openalex_abstract(work.get("abstract_inverted_index")),
                max_length=3500,
            )
            primary_loc = work.get("primary_location") or {}
            source_info = primary_loc.get("source") or {}
            venue = source_info.get("display_name")
            pdf_url = primary_loc.get("pdf_url")
            work_type = (work.get("type") or "").lower()
            is_preprint = work_type == "preprint"

            results.append(
                RawAcademicResult(
                    paper_title=title,
                    authors=authors,
                    publication_year=work.get("publication_year"),
                    abstract=abstract,
                    doi=doi,
                    paper_url=paper_url,
                    pdf_url=pdf_url.strip() if isinstance(pdf_url, str) and pdf_url.strip() else None,
                    access_level=AccessLevel.ABSTRACT,
                    provider="openalex",
                    venue=str(venue).strip() if venue else None,
                    is_preprint=is_preprint,
                    relevance_score=0.8,
                )
            )
        return results


class CompositeAcademicSearchClient(BaseAcademicSearchClient):
    """Combines primary (arXiv) and optional secondary (OpenAlex) academic providers."""

    provider_name = "composite_academic"

    def __init__(self, clients: list[BaseAcademicSearchClient]) -> None:
        self._clients = clients
        self.partial_errors: list[str] = []

    def search(self, query: str, max_results: int = 5) -> list[RawAcademicResult]:
        combined: list[RawAcademicResult] = []
        self.partial_errors = []
        errors: list[str] = []

        for client in self._clients:
            try:
                combined.extend(client.search(query=query, max_results=max_results))
            except Exception as exc:
                err_msg = f"{client.provider_name} error for '{query}': {exc}"
                logger.warning(err_msg)
                errors.append(err_msg)
                self.partial_errors.append(err_msg)

        if not combined and len(errors) == len(self._clients) and errors:
            raise AcademicSearchError("; ".join(errors))
        return combined[: max_results * len(self._clients)]


class MockAcademicSearchClient(BaseAcademicSearchClient):
    """Deterministic offline academic search client for tests and offline demos."""

    provider_name = "mock_arxiv"

    def __init__(
        self,
        canned_results: list[RawAcademicResult] | None = None,
        error_to_raise: Exception | None = None,
    ) -> None:
        self._canned_results = canned_results
        self._error_to_raise = error_to_raise
        self.queries_executed: list[str] = []

    def search(self, query: str, max_results: int = 5) -> list[RawAcademicResult]:
        self.queries_executed.append(query)
        if self._error_to_raise is not None:
            raise self._error_to_raise
        if self._canned_results is not None:
            return [
                item.model_copy(
                    update={
                        "paper_title": sanitize_untrusted_text(item.paper_title, max_length=350),
                        "abstract": sanitize_untrusted_text(item.abstract, max_length=3500),
                    }
                )
                for item in self._canned_results[:max_results]
            ]

        slug = re.sub(r"[^a-z0-9]+", "", query.lower())[:12] or "research"
        # zlib.crc32 is stable across processes (built-in hash() is randomized per run)
        paper_number = zlib.crc32(slug.encode("utf-8")) % 90000 + 10000
        return [
            RawAcademicResult(
                paper_title=f"Empirical Evaluation of {query[:55]}",
                authors=["A. Researcher", "B. Scientist"],
                publication_year=2025,
                abstract=(
                    f"This preprint investigates {query}. Controlled experiments demonstrate "
                    "measurable trade-offs in throughput, robustness, and deployment cost."
                ),
                doi=f"10.48550/arXiv.2501.{paper_number}",
                paper_url=f"https://arxiv.org/abs/2501.{paper_number}",
                pdf_url=f"https://arxiv.org/pdf/2501.{paper_number}",
                access_level=AccessLevel.ABSTRACT,
                provider="arxiv",
                is_preprint=True,
                relevance_score=0.88,
            )
        ][:max_results]

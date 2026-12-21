"""Research tools for web/academic retrieval, source registry management, and validation."""

from tools.academic_search import (
    AcademicSearchError,
    AcademicSearchRateLimitError,
    AcademicSearchTimeoutError,
    ArxivSearchClient,
    BaseAcademicSearchClient,
    CompositeAcademicSearchClient,
    MockAcademicSearchClient,
    OpenAlexSearchClient,
    RawAcademicResult,
)
from tools.citation_validator import CitationValidator, extract_inline_citation_numbers
from tools.source_registry import SourceRegistry
from tools.source_validator import SourceValidationReport, SourceValidator
from tools.web_search import (
    BaseWebSearchClient,
    MockWebSearchClient,
    RawWebResult,
    TavilyWebSearchClient,
    WebSearchConfigurationError,
    WebSearchError,
    WebSearchRateLimitError,
    WebSearchTimeoutError,
    sanitize_untrusted_text,
    wrap_untrusted_content,
)

__all__ = [
    "AcademicSearchError",
    "AcademicSearchRateLimitError",
    "AcademicSearchTimeoutError",
    "ArxivSearchClient",
    "BaseAcademicSearchClient",
    "BaseWebSearchClient",
    "CitationValidator",
    "CompositeAcademicSearchClient",
    "MockAcademicSearchClient",
    "MockWebSearchClient",
    "OpenAlexSearchClient",
    "RawAcademicResult",
    "RawWebResult",
    "SourceRegistry",
    "SourceValidationReport",
    "SourceValidator",
    "TavilyWebSearchClient",
    "WebSearchConfigurationError",
    "WebSearchError",
    "WebSearchRateLimitError",
    "WebSearchTimeoutError",
    "extract_inline_citation_numbers",
    "sanitize_untrusted_text",
    "wrap_untrusted_content",
]

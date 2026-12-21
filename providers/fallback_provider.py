"""LLM provider chain: use the primary model, switch to a backup when it becomes unusable.

Free-tier API keys run out of daily quota quickly (a multi-agent run makes 6-10
requests). Without a fallback, a quota error in the last step (Critic or Writer)
throws away all research collected so far. This wrapper tries each provider in
order and remembers every switch so the report can state which calls were
answered by the backup model.
"""

from __future__ import annotations

import logging
from typing import Any, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel

from providers.llm_provider import (
    BaseLLMProvider,
    LLMResponse,
    ProviderConfigurationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)

logger = logging.getLogger("researchai.providers")

T = TypeVar("T", bound=BaseModel)

# Errors after which another provider may succeed (quota, unusable model/key, timeout)
_SWITCH_ON = (ProviderRateLimitError, ProviderConfigurationError, ProviderTimeoutError)
# A provider with this many temporary failures is not tried again in this run
MAX_TEMPORARY_FAILURES = 2


def _is_temporary(exc: Exception) -> bool:
    """Timeouts and short rate limits pass; a used-up quota or a rejected key does not."""
    if isinstance(exc, ProviderTimeoutError):
        return True
    return isinstance(exc, ProviderRateLimitError) and "quota exhausted" not in str(exc)


class FallbackLLMProvider(BaseLLMProvider):
    """Tries providers in order; once one fails with a switchable error it is skipped.

    If every provider has been skipped, those with a temporary failure get one more chance.
    """

    def __init__(self, providers: list[BaseLLMProvider]) -> None:
        if not providers:
            raise ValueError("FallbackLLMProvider needs at least one provider.")
        primary = providers[0]
        super().__init__(model=primary.model_name, temperature=primary.temperature,
                         max_tokens=primary.max_tokens, timeout_seconds=primary.timeout_seconds,
                         max_retries=primary.max_retries)
        self.providers = providers
        self.provider_name = primary.provider_name
        self._disabled: set[int] = set()
        self._failures: dict[int, int] = {}
        self._last_errors: dict[int, Exception] = {}
        self.events: list[str] = []  # human-readable record of every switch

    def _build_chat_model(self) -> BaseChatModel | None:  # pragma: no cover - not used directly
        return None

    def _call(self, method: str, *args: Any) -> Any:
        last_error: Exception | None = None
        # Step 1: providers still in use; if none is left, those that only failed temporarily
        indexes = [i for i in range(len(self.providers)) if i not in self._disabled]
        if not indexes:
            indexes = [
                i for i, exc in sorted(self._last_errors.items())
                if _is_temporary(exc) and self._failures[i] < MAX_TEMPORARY_FAILURES
            ]
        # Step 2: try them in order
        for position, index in enumerate(indexes):
            provider = self.providers[index]
            try:
                result = getattr(provider, method)(*args)
            except _SWITCH_ON as exc:
                last_error = exc
                self._disabled.add(index)
                self._last_errors[index] = exc
                self._failures[index] = self._failures.get(index, 0) + 1
                logger.warning("%s/%s failed: %s", provider.provider_name, provider.model_name, exc)
                if position + 1 < len(indexes):
                    nxt = self.providers[indexes[position + 1]]
                    self.events.append(
                        f"{provider.provider_name}/{provider.model_name} unavailable ({type(exc).__name__}); "
                        f"switched to {nxt.provider_name}/{nxt.model_name}."
                    )
            else:
                self._disabled.discard(index)
                return result
        # Step 3: nothing answered; report the real cause
        raise last_error or self._last_errors[max(self._last_errors)]

    def generate(self, prompt: Any, system_prompt: str | None = None) -> LLMResponse:
        return self._call("generate", prompt, system_prompt)

    def generate_structured(self, prompt: str, schema: type[T], system_prompt: str | None = None) -> tuple[T, LLMResponse]:
        return self._call("generate_structured", prompt, schema, system_prompt)

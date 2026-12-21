"""Abstract LLM provider interface, structured output helpers, and retry logic."""

from __future__ import annotations

import json
import logging
import random
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger("researchai.providers")

T = TypeVar("T", bound=BaseModel)


class LLMProviderError(Exception):
    """Base exception for LLM provider failures."""


class ProviderConfigurationError(LLMProviderError):
    """Raised when required provider credentials or settings are missing."""


class ProviderRateLimitError(LLMProviderError):
    """Raised when an upstream LLM provider returns a rate limit error."""


class ProviderTimeoutError(LLMProviderError):
    """Raised when an LLM request exceeds the configured timeout."""


class ProviderInvocationError(LLMProviderError):
    """Raised when an LLM invocation fails after retries."""


class LLMResponse(BaseModel):
    """Normalized response returned by any LLM provider."""

    content: str
    provider: str
    model: str
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    latency_seconds: float = Field(default=0.0, ge=0.0)


def extract_json_object(raw_text: str) -> str:
    """Extract a JSON object substring from markdown code fences or prose."""
    cleaned = raw_text.strip()
    fenced_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fenced_match:
        return fenced_match.group(1).strip()
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        return cleaned[first_brace : last_brace + 1]
    return cleaned


def extract_token_usage(message: Any) -> tuple[int, int, int]:
    """Extract (prompt_tokens, completion_tokens, total_tokens) from a LangChain message."""
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        prompt = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        completion = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or (prompt + completion))
        return prompt, completion, total

    resp_meta = getattr(message, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
        if isinstance(token_usage, dict):
            prompt = int(token_usage.get("prompt_tokens") or token_usage.get("input_tokens") or 0)
            completion = int(token_usage.get("completion_tokens") or token_usage.get("output_tokens") or 0)
            total = int(token_usage.get("total_tokens") or (prompt + completion))
            return prompt, completion, total

    return 0, 0, 0


# HTTP status codes must match as whole numbers: long quota messages contain digit runs
# (e.g. retry delays) in which "403" or "404" can appear by accident.
_CONFIGURATION_STATUS_RE = re.compile(r"(?<!\d)(401|403|404)(?!\d)")
_CONFIGURATION_MARKERS = (
    "not_found",
    "is no longer available",
    "permission_denied",
    "unauthenticated",
    "api key not valid",
    "api_key_invalid",
    "invalid api key",
    "incorrect api key",
)


def _is_configuration_error(exc: Exception) -> bool:
    """Errors that retrying cannot fix: unknown/retired model, invalid or unauthorized key."""
    msg = str(exc).lower()
    if any(marker in msg for marker in ("429", "resource_exhausted", "rate limit", "quota")):
        return False  # usage limits are rate-limit errors, never configuration errors
    return bool(_CONFIGURATION_STATUS_RE.search(msg)) or any(m in msg for m in _CONFIGURATION_MARKERS)


def message_text(message: Any) -> str:
    """Plain text of a chat message.

    Newer chat models (e.g. Gemini 3 "thinking" models) return ``content`` as a list of
    content blocks instead of a string; ``str(content)`` would leak the block structure.
    """
    text = getattr(message, "text", None)
    if callable(text):
        text = text()
    if isinstance(text, str):
        return text
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)


MAX_RATE_LIMIT_WAIT_SECONDS = 90
_RETRY_DELAY_RE = re.compile(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", re.IGNORECASE)
# Gemini says "Please retry in 19h38m9s", Groq/OpenAI say "Please try again in 14.925s"
_RETRY_IN_RE = re.compile(r"(?:retry|try again) in\s+(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:(\d+(?:\.\d+)?)s)?", re.IGNORECASE)


def _retry_after_seconds(exc: Exception) -> float | None:
    """Server-suggested wait before retrying (Gemini 429 'retryDelay' / 'Please retry in ...')."""
    msg = str(exc)
    match = _RETRY_DELAY_RE.search(msg)
    if match:
        return float(match.group(1))
    match = _RETRY_IN_RE.search(msg)
    if match and any(match.groups()):
        hours, minutes, seconds = (float(g) if g else 0.0 for g in match.groups())
        return hours * 3600 + minutes * 60 + seconds
    return None


def _is_daily_quota(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "per day" in msg or "perday" in msg


def _format_wait(seconds: float | None) -> str:
    if seconds is None:
        return "an unknown time"
    hours, rest = divmod(int(seconds), 3600)
    minutes = rest // 60
    return f"about {hours}h {minutes}m" if hours else f"about {max(1, minutes)} min"


def _is_timeout(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in ("timeout", "timed out", "deadline"))


def _is_transient_error(exc: Exception) -> tuple[bool, bool]:
    """Return (is_transient, is_rate_limit) based on exception class/message."""
    msg = str(exc).lower()
    is_rate_limit = any(
        marker in msg for marker in ("429", "rate limit", "ratelimit", "resource exhausted", "quota")
    )
    is_timeout = any(marker in msg for marker in ("timeout", "timed out", "deadline exceeded"))
    is_server_transient = any(
        marker in msg for marker in ("500", "502", "503", "504", "temporarily unavailable", "connection")
    )
    return (is_rate_limit or is_timeout or is_server_transient), is_rate_limit


class BaseLLMProvider(ABC):
    """Abstract base class for LangChain-backed and mock LLM providers."""

    provider_name: str = "base"

    def __init__(
        self,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        timeout_seconds: int = 60,
        max_retries: int = 3,
    ) -> None:
        self.model_name = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    @abstractmethod
    def _build_chat_model(self) -> BaseChatModel | None:
        """Instantiate the underlying LangChain BaseChatModel (or None for Mock)."""

    def _build_messages(
        self,
        prompt_or_messages: str | list[BaseMessage],
        system_prompt: str | None = None,
    ) -> list[BaseMessage]:
        messages: list[BaseMessage] = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        if isinstance(prompt_or_messages, str):
            messages.append(HumanMessage(content=prompt_or_messages))
        else:
            messages.extend(prompt_or_messages)
        return messages

    def _invoke_with_backoff(self, fn: Callable[[], Any]) -> Any:
        """Execute an LLM call with exponential backoff and jitter on transient errors."""
        attempt = 0
        while True:
            try:
                return fn()
            except ProviderConfigurationError:
                raise
            except Exception as exc:
                if _is_configuration_error(exc):
                    raise ProviderConfigurationError(
                        f"{self.provider_name} rejected the request for model '{self.model_name}'. "
                        "Check LLM_MODEL and the API key in .env (or the model in Settings). "
                        f"Provider response: {exc}"
                    ) from exc
                is_transient, is_rate_limit = _is_transient_error(exc)
                server_wait = _retry_after_seconds(exc) if is_rate_limit else None
                if is_rate_limit and (
                    _is_daily_quota(exc)
                    or (server_wait is not None and server_wait > MAX_RATE_LIMIT_WAIT_SECONDS)
                ):
                    # Retrying cannot help until the quota resets (e.g. free-tier requests per day)
                    reset = f" It resets in {_format_wait(server_wait)}." if server_wait else ""
                    raise ProviderRateLimitError(
                        f"{self.provider_name} quota exhausted for model '{self.model_name}'.{reset} "
                        "Options: wait for the reset, choose another model in Settings (quotas are "
                        "counted per model), enable billing for the API key, or switch provider. "
                        f"Provider response: {exc}"
                    ) from exc
                # A request that exceeded its deadline usually does so again: retry at most once
                retry_limit = min(self.max_retries, 1) if _is_timeout(exc) else self.max_retries
                if not is_transient or attempt >= retry_limit:
                    if is_rate_limit:
                        raise ProviderRateLimitError(
                            f"{self.provider_name} rate limit exceeded: {exc}"
                        ) from exc
                    if _is_timeout(exc):
                        raise ProviderTimeoutError(
                            f"{self.provider_name} request timed out: {exc}"
                        ) from exc
                    raise ProviderInvocationError(
                        f"{self.provider_name} invocation failed: {exc}"
                    ) from exc

                if server_wait is not None:
                    # Per-minute limits: wait as long as the server asks instead of guessing
                    delay = server_wait + random.uniform(0.2, 1.0)
                else:
                    delay = min(16.0, (2**attempt) + random.uniform(0.05, 0.35))
                logger.warning(
                    "Transient %s error on attempt %d/%d; retrying in %.2fs",
                    self.provider_name,
                    attempt + 1,
                    self.max_retries,
                    delay,
                )
                time.sleep(delay)
                attempt += 1

    def generate(
        self,
        prompt: str | list[BaseMessage],
        system_prompt: str | None = None,
    ) -> LLMResponse:
        """Generate a text response using the configured chat model."""
        chat_model = self._build_chat_model()
        if chat_model is None:
            raise ProviderConfigurationError(f"{self.provider_name} has no chat model configured.")
        messages = self._build_messages(prompt, system_prompt=system_prompt)
        started = time.perf_counter()
        result: AIMessage = self._invoke_with_backoff(lambda: chat_model.invoke(messages))
        latency = time.perf_counter() - started
        content = message_text(result)
        prompt_t, comp_t, total_t = extract_token_usage(result)
        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=self.model_name,
            prompt_tokens=prompt_t,
            completion_tokens=comp_t,
            total_tokens=total_t,
            latency_seconds=round(latency, 4),
        )

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        system_prompt: str | None = None,
    ) -> tuple[T, LLMResponse]:
        """Generate a response validated against a Pydantic model schema."""
        chat_model = self._build_chat_model()
        if chat_model is None:
            raise ProviderConfigurationError(f"{self.provider_name} has no chat model configured.")

        messages = self._build_messages(prompt, system_prompt=system_prompt)
        started = time.perf_counter()

        try:
            structured_runnable = chat_model.with_structured_output(schema, include_raw=True)
            raw_output = self._invoke_with_backoff(lambda: structured_runnable.invoke(messages))
            latency = time.perf_counter() - started
            if isinstance(raw_output, dict) and raw_output.get("parsed") is not None:
                parsed_obj = raw_output["parsed"]
                raw_msg = raw_output.get("raw")
                prompt_t, comp_t, total_t = extract_token_usage(raw_msg)
                return parsed_obj, LLMResponse(
                    content=parsed_obj.model_dump_json(),
                    provider=self.provider_name,
                    model=self.model_name,
                    prompt_tokens=prompt_t,
                    completion_tokens=comp_t,
                    total_tokens=total_t,
                    latency_seconds=round(latency, 4),
                )
        except (ProviderConfigurationError, ProviderRateLimitError, ProviderTimeoutError):
            # A second (JSON-mode) call would fail the same way; report the real problem at once.
            raise
        except Exception as exc:
            logger.debug(
                "Native structured output unavailable or failed for %s (%s); falling back to JSON parsing.",
                self.provider_name,
                exc,
            )

        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        json_instruction = (
            f"{prompt}\n\n"
            "Respond ONLY with a valid JSON object conforming strictly to this JSON Schema:\n"
            f"{schema_json}"
        )
        llm_resp = self.generate(json_instruction, system_prompt=system_prompt)
        extracted = extract_json_object(llm_resp.content)
        try:
            parsed = schema.model_validate_json(extracted)
        except ValidationError as val_err:
            raise ProviderInvocationError(
                f"Failed to validate structured output for {schema.__name__}: {val_err}"
            ) from val_err
        return parsed, llm_resp

    def health_check(self) -> bool:
        """Perform a lightweight connectivity check against the provider."""
        response = self.generate("Reply with OK.")
        return bool(response.content.strip())

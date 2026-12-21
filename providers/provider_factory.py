"""Factory for instantiating configured LLM providers."""

from __future__ import annotations

from config import DEFAULT_MODELS_BY_PROVIDER, Settings, get_settings
from providers.alternative_providers import (
    GroqLLMProvider,
    MockLLMProvider,
    OllamaLLMProvider,
    OpenAILLMProvider,
)
from providers.gemini_provider import GeminiLLMProvider
from providers.llm_provider import BaseLLMProvider, ProviderConfigurationError

SUPPORTED_PROVIDERS = ("gemini", "openai", "groq", "ollama", "mock")


def create_llm_provider(
    settings: Settings | None = None,
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> BaseLLMProvider:
    """Create an LLM provider instance from application Settings and optional overrides."""
    cfg = settings or get_settings()
    selected_provider = (provider or cfg.llm_provider).strip().lower()
    if selected_provider not in SUPPORTED_PROVIDERS:
        raise ProviderConfigurationError(
            f"Unsupported LLM provider {selected_provider!r}. "
            f"Choose one of: {', '.join(SUPPORTED_PROVIDERS)}."
        )

    selected_model = (
        model.strip()
        if model and model.strip()
        else (
            cfg.llm_model
            if selected_provider == cfg.llm_provider
            else DEFAULT_MODELS_BY_PROVIDER[selected_provider]
        )
    )
    resolved_temp = cfg.llm_temperature if temperature is None else temperature
    resolved_max_tokens = cfg.llm_max_tokens if max_tokens is None else max_tokens

    if selected_provider == "gemini":
        return GeminiLLMProvider(
            api_key=cfg.get_google_api_key(),
            model=selected_model,
            temperature=resolved_temp,
            max_tokens=resolved_max_tokens,
            timeout_seconds=cfg.llm_timeout_seconds,
            max_retries=cfg.max_backoff_retries,
            thinking_level=cfg.llm_thinking_level,
        )
    if selected_provider == "openai":
        return OpenAILLMProvider(
            api_key=cfg.get_secret_value("openai_api_key"),
            model=selected_model,
            temperature=resolved_temp,
            max_tokens=resolved_max_tokens,
            timeout_seconds=cfg.llm_timeout_seconds,
            max_retries=cfg.max_backoff_retries,
        )
    if selected_provider == "groq":
        return GroqLLMProvider(
            api_key=cfg.get_secret_value("groq_api_key"),
            model=selected_model,
            temperature=resolved_temp,
            max_tokens=resolved_max_tokens,
            timeout_seconds=cfg.llm_timeout_seconds,
            max_retries=cfg.max_backoff_retries,
        )
    if selected_provider == "ollama":
        return OllamaLLMProvider(
            base_url=cfg.ollama_base_url,
            model=selected_model,
            temperature=resolved_temp,
            max_tokens=resolved_max_tokens,
            timeout_seconds=cfg.llm_timeout_seconds,
            max_retries=cfg.max_backoff_retries,
        )
    return MockLLMProvider(model=selected_model)

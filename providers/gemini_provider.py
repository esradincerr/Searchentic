"""Google Gemini LLM provider implementation via LangChain."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from providers.llm_provider import BaseLLMProvider, ProviderConfigurationError


class GeminiLLMProvider(BaseLLMProvider):
    """Primary LLM provider backed by Google Gemini via langchain-google-genai."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str | None,
        model: str = "gemini-3-flash-preview",
        temperature: float = 0.2,
        max_tokens: int = 4096,
        timeout_seconds: int = 120,
        max_retries: int = 3,
        thinking_level: str | None = "low",
    ) -> None:
        super().__init__(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )
        self._api_key = api_key.strip() if api_key else None
        self._thinking_level = thinking_level
        self._chat_model: BaseChatModel | None = None

    @property
    def thinking_config(self) -> dict[str, str] | None:
        """thinking_level is a Gemini 3+ setting; older models (e.g. 2.x) use other controls."""
        if not self._thinking_level or self.model_name.startswith(("gemini-1", "gemini-2")):
            return None
        return {"thinking_level": self._thinking_level.upper()}

    def _build_chat_model(self) -> BaseChatModel:
        if not self._api_key:
            raise ProviderConfigurationError(
                "Google Gemini API key is not configured. Set GOOGLE_API_KEY or GEMINI_API_KEY in .env."
            )
        if self._chat_model is None:
            from langchain_google_genai import ChatGoogleGenerativeAI

            self._chat_model = ChatGoogleGenerativeAI(
                model=self.model_name,
                google_api_key=self._api_key,
                temperature=self.temperature,
                max_output_tokens=self.max_tokens,
                timeout=self.timeout_seconds,
                max_retries=0,  # Retry/backoff handled uniformly in BaseLLMProvider
                thinking_config=self.thinking_config,
            )
        return self._chat_model


def list_gemini_models(api_key: str) -> list[str]:
    """Model IDs this API key can call with generateContent (read-only, free API call)."""
    from google import genai

    client = genai.Client(api_key=api_key)
    names: list[str] = []
    for model in client.models.list():
        if "generateContent" in (getattr(model, "supported_actions", None) or []):
            names.append(model.name.removeprefix("models/"))
    return sorted(names)


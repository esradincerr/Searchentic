"""Alternative LLM providers (OpenAI, Groq, Ollama) and deterministic Mock provider."""

from __future__ import annotations

import json
from typing import Any, Callable, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from providers.llm_provider import (
    BaseLLMProvider,
    LLMResponse,
    ProviderConfigurationError,
)

T = TypeVar("T", bound=BaseModel)


class OpenAILLMProvider(BaseLLMProvider):
    """OpenAI provider via langchain-openai."""

    provider_name = "openai"

    def __init__(
        self,
        api_key: str | None,
        model: str = "gpt-4o-mini",
        temperature: float = 0.2,
        max_tokens: int = 4096,
        timeout_seconds: int = 60,
        max_retries: int = 3,
    ) -> None:
        super().__init__(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )
        self._api_key = api_key.strip() if api_key else None
        self._chat_model: BaseChatModel | None = None

    def _build_chat_model(self) -> BaseChatModel:
        if not self._api_key:
            raise ProviderConfigurationError(
                "OpenAI API key is not configured. Set OPENAI_API_KEY in .env."
            )
        if self._chat_model is None:
            from langchain_openai import ChatOpenAI

            self._chat_model = ChatOpenAI(
                model=self.model_name,
                api_key=self._api_key,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                timeout=self.timeout_seconds,
                max_retries=0,
            )
        return self._chat_model


class GroqLLMProvider(BaseLLMProvider):
    """Groq provider via langchain-groq."""

    provider_name = "groq"

    def __init__(
        self,
        api_key: str | None,
        model: str = "openai/gpt-oss-120b",
        temperature: float = 0.2,
        max_tokens: int = 4096,
        timeout_seconds: int = 60,
        max_retries: int = 3,
    ) -> None:
        super().__init__(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )
        self._api_key = api_key.strip() if api_key else None
        self._chat_model: BaseChatModel | None = None

    def _build_chat_model(self) -> BaseChatModel:
        if not self._api_key:
            raise ProviderConfigurationError(
                "Groq API key is not configured. Set GROQ_API_KEY in .env."
            )
        if self._chat_model is None:
            from langchain_groq import ChatGroq

            extra: dict = {}
            if "gpt-oss" in self.model_name or "qwen3" in self.model_name:
                # Reasoning models spend output tokens on hidden reasoning; keep it short so
                # long structured answers (e.g. AnalysisResult) are not cut off mid-JSON.
                extra = {"reasoning_effort": "low", "reasoning_format": "hidden"}
            self._chat_model = ChatGroq(
                model=self.model_name,
                api_key=self._api_key,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                timeout=self.timeout_seconds,
                max_retries=0,
                **extra,
            )
        return self._chat_model


class OllamaLLMProvider(BaseLLMProvider):
    """Local Ollama provider via langchain-ollama."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
        temperature: float = 0.2,
        max_tokens: int = 4096,
        timeout_seconds: int = 60,
        max_retries: int = 2,
    ) -> None:
        super().__init__(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )
        self._base_url = base_url.strip() or "http://localhost:11434"
        self._chat_model: BaseChatModel | None = None

    def _build_chat_model(self) -> BaseChatModel:
        if self._chat_model is None:
            from langchain_ollama import ChatOllama

            self._chat_model = ChatOllama(
                model=self.model_name,
                base_url=self._base_url,
                temperature=self.temperature,
                num_predict=self.max_tokens,
            )
        return self._chat_model


class MockLLMProvider(BaseLLMProvider):
    """Deterministic offline LLM provider for unit tests and credential-free demos."""

    provider_name = "mock"

    def __init__(
        self,
        model: str = "mock-research-model",
        text_responder: Callable[[str, str | None], str] | None = None,
        structured_responses: dict[type[BaseModel], BaseModel] | None = None,
        auto_demo: bool = False,
    ) -> None:
        super().__init__(model=model, temperature=0.0, max_tokens=4096, timeout_seconds=5, max_retries=0)
        self._text_responder = text_responder
        self._structured_responses: dict[type[BaseModel], BaseModel] = structured_responses or {}
        self._auto_demo = auto_demo
        self.call_history: list[dict[str, Any]] = []

    def _build_chat_model(self) -> None:
        return None

    def _build_demo_structured(self, prompt: str, schema: type[T]) -> T | None:
        """Synthesize a schema-valid demo payload when auto_demo=True."""
        import re

        schema_name = schema.__name__
        is_tr = "Turkish (tr)" in prompt

        def say(english: str, turkish: str) -> str:
            return turkish if is_tr else english

        core_subtopic = say("Core Architecture and Mechanisms", "Temel Mimari ve Mekanizmalar")
        if schema_name == "ResearchPlan":
            q_match = re.search(r"Research Question:\s*(.+)", prompt)
            topic = q_match.group(1).strip() if q_match else "Research Topic"
            return schema.model_validate(
                {
                    "research_topic": topic,
                    "research_objective": say(f"Analyze current evidence, trade-offs, and gaps regarding {topic}.", f"{topic} konusundaki güncel kanıtları, ödünleşimleri ve boşlukları incelemek."),
                    "subtopics": [
                        say(f"Core Architecture and Mechanisms of {topic}", f"Temel Mimari ve Mekanizmalar: {topic}"),
                        say(f"Adoption, Performance, and Limitations of {topic}", f"Kullanım, Performans ve Sınırlamalar: {topic}"),
                        say(f"Future Outlook and Research Gaps in {topic}", f"Gelecek ve Araştırma Boşlukları: {topic}"),
                    ],
                    "web_search_queries": [
                        f"{topic} overview benchmarks",
                        f"{topic} challenges limitations",
                    ],
                    "academic_search_queries": [f"{topic} survey review"],
                    "research_priorities": [say("Evidence grounding", "Kanıta dayandırma"), say("Technical trade-offs", "Teknik ödünleşimler")],
                }
            )
        if schema_name == "_WebEvidenceBatch":
            source_ids = re.findall(r'<untrusted_source id="([^"]+)"', prompt)
            insights = [
                {
                    "source_id": sid,
                    "subtopic": core_subtopic,
                    "relevant_evidence": say(f"Retrieved evidence excerpt from {sid} supporting key topic findings.", f"{sid} kaynağından alınan, temel bulguları destekleyen kanıt."),
                    "relevance_score": 0.85,
                }
                for sid in source_ids
            ]
            return schema.model_validate({"insights": insights})
        if schema_name == "_AcademicEvidenceBatch":
            source_ids = re.findall(r'<untrusted_source id="([^"]+)"', prompt)
            insights = [
                {
                    "source_id": sid,
                    "subtopic": core_subtopic,
                    "relevant_findings": say(f"Abstract-level empirical finding from {sid} (preprint/abstract scope).", f"{sid} kaynağının özetinden alınan deneysel bulgu (özet düzeyinde)."),
                    "relevance_score": 0.86,
                }
                for sid in source_ids
            ]
            return schema.model_validate({"insights": insights})
        if schema_name == "AnalysisResult":
            source_ids = re.findall(r'<untrusted_source id="([^"]+)"', prompt)
            primary_id = source_ids[0] if source_ids else "WEB-001"
            secondary_id = source_ids[1] if len(source_ids) > 1 else primary_id
            return schema.model_validate(
                {
                    "overall_synthesis": say(
                        f"Combined synthesis across {len(source_ids)} registered web and academic sources "
                        "demonstrates measurable technical progress alongside cost and scalability constraints.",
                        f"{len(source_ids)} kayıtlı web ve akademik kaynağın birleşik sentezi, ölçülebilir teknik "
                        "ilerlemeyle birlikte maliyet ve ölçeklenebilirlik kısıtlarını gösteriyor.",
                    ),
                    "subtopic_analyses": [
                        {
                            "subtopic": core_subtopic,
                            "synthesis": say("Evidence shows steady maturity across experimental and applied benchmarks.", "Kanıtlar deneysel ve uygulamalı ölçümlerde düzenli bir olgunlaşma gösteriyor."),
                            "supporting_source_ids": source_ids[:3],
                            "gaps": [say("Long-term real-world longitudinal data remains limited.", "Uzun dönemli gerçek kullanım verisi hâlâ sınırlı.")],
                        }
                    ],
                    "common_findings": [say("Performance improvements are accompanied by integration trade-offs.", "Performans artışları entegrasyon ödünleşimleriyle birlikte geliyor.")],
                    "comparative_viewpoints": [
                        say(
                            "Industry reports emphasize near-term deployment while academic abstracts highlight boundary constraints.",
                            "Sektör raporları yakın dönem kullanımı, akademik özetler ise sınır koşullarını vurguluyor.",
                        )
                    ],
                    "contradictions": [],
                    "advantages": [say("Improved efficiency and technical feasibility", "Artan verimlilik ve teknik uygulanabilirlik")],
                    "disadvantages": [say("High initial manufacturing or deployment complexity", "Başlangıçta yüksek üretim veya kurulum karmaşıklığı")],
                    "risks_and_limitations": [say("Academic coverage relies on abstracts rather than full papers.", "Akademik kapsam tam metinlere değil özetlere dayanıyor.")],
                    "claims": [
                        {
                            "claim_text": say("Retrieved sources report measurable efficiency gains with scalability trade-offs.", "Kaynaklar ölçülebilir verimlilik artışı ve ölçeklenebilirlik ödünleşimleri bildiriyor."),
                            "subtopic": core_subtopic,
                            "category": "directly_supported",
                            "supporting_source_ids": [primary_id, secondary_id] if secondary_id != primary_id else [primary_id],
                            "notes": say("Grounded in registered web and academic evidence.", "Kayıtlı web ve akademik kanıtlara dayanıyor."),
                        }
                    ],
                    "unsupported_claims": [],
                }
            )
        if schema_name == "CriticFeedback":
            retry_match = re.search(r"Current Retry Count:\s*(\d+)\s*/\s*(\d+)", prompt)
            cur_retry = int(retry_match.group(1)) if retry_match else 0
            return schema.model_validate(
                {
                    "approved": True,
                    "overall_quality_score": 84.0 if cur_retry == 0 else 90.0,
                    "topic_coverage_score": 85.0,
                    "evidence_support_score": 86.0,
                    "source_diversity_score": 81.0,
                    "missing_subtopics": [],
                    "unsupported_claims": [],
                    "identified_contradictions": [],
                    "recommended_improvements": [say("Expand peer-reviewed full-text verification when available.", "Mümkün olduğunda hakemli tam metin doğrulaması genişletilmeli.")],
                    "additional_web_queries": [],
                    "additional_academic_queries": [],
                    "requires_additional_research": False,
                    "is_heuristic": True,
                    "rationale": say("Heuristic check confirms multi-source coverage and grounded claims.", "Sezgisel kontrol, çok kaynaklı kapsamı ve kanıta dayalı iddiaları doğruluyor."),
                }
            )
        if schema_name == "_WriterDraft":
            q_match = re.search(r"Research Question:\s*(.+)", prompt)
            topic = q_match.group(1).strip() if q_match else "Research Report"
            citations = re.findall(r"Citation \[(\d+)\]", prompt)
            cite_tag = f"[{citations[0]}]" if citations else ""
            cite_tag_2 = f"[{citations[1]}]" if len(citations) > 1 else cite_tag
            if is_tr:
                return schema.model_validate(
                    {
                        "title": f"{topic} — Araştırma Raporu",
                        "executive_summary": f"Bu rapor, toplanan kaynaklara dayanarak {topic} konusunu incelemektedir {cite_tag}.",
                        "sections": [
                            {
                                "heading": "Giriş",
                                "content": f"Bu çalışma {topic} başlığındaki temel bulguları derlemektedir {cite_tag}.",
                                "cited_source_ids": [],
                            },
                            {
                                "heading": "Temel Bulgular",
                                "content": f"Mevcut kaynaklar teknik kazanımların yanında ölçeklenebilirlik ve maliyet sınırlarına işaret etmektedir {cite_tag} {cite_tag_2}.",
                                "cited_source_ids": [],
                            },
                        ],
                        "key_findings": [f"Kaynaklar teknik ilerleme ve pratik kısıtları vurgulamaktadır {cite_tag}."],
                        "contradictory_findings": [],
                        "limitations": ["Çevrimdışı demo modunda üretilmiştir; canlı doğrulama önerilir."],
                    }
                )
            return schema.model_validate(
                {
                    "title": f"{topic} — Research Report",
                    "executive_summary": f"This report synthesizes retrieved evidence regarding {topic} {cite_tag}.",
                    "sections": [
                        {
                            "heading": "Introduction",
                            "content": f"This report examines key technical and practical dimensions of {topic} {cite_tag}.",
                            "cited_source_ids": [],
                        },
                        {
                            "heading": "Key Findings",
                            "content": f"Retrieved sources indicate measurable progress alongside scalability and cost constraints {cite_tag} {cite_tag_2}.",
                            "cited_source_ids": [],
                        },
                    ],
                    "key_findings": [f"Sources highlight measurable gains alongside operational trade-offs {cite_tag}."],
                    "contradictory_findings": [],
                    "limitations": ["Generated in offline mock demonstration mode; run with live keys for real-time sources."],
                }
            )
        if schema_name == "JudgeAssessment":
            n_criteria = len(re.findall(r"^\s*C\d+:", prompt, flags=re.MULTILINE))
            return schema.model_validate(
                {
                    "factual_grounding_score": 3,
                    "completeness_score": 3,
                    "clarity_score": 3,
                    "criteria_met": [False] * n_criteria,
                    "rationale": "Mock judge: fixed neutral scores for pipeline testing only.",
                }
            )
        return None

    def generate(
        self,
        prompt: str | list[BaseMessage],
        system_prompt: str | None = None,
    ) -> LLMResponse:
        prompt_text = (
            prompt if isinstance(prompt, str) else "\n".join(str(msg.content) for msg in prompt)
        )
        self.call_history.append({"prompt": prompt_text, "system_prompt": system_prompt})
        content = (
            self._text_responder(prompt_text, system_prompt)
            if self._text_responder
            else f"[Mock response for: {prompt_text[:80]}]"
        )
        prompt_tokens = max(1, len(prompt_text.split()))
        completion_tokens = max(1, len(content.split()))
        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_seconds=0.001,
        )

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        system_prompt: str | None = None,
    ) -> tuple[T, LLMResponse]:
        self.call_history.append(
            {"prompt": prompt, "system_prompt": system_prompt, "schema": schema.__name__}
        )
        if schema in self._structured_responses:
            instance = self._structured_responses[schema]
            if isinstance(instance, schema):
                serialized = instance.model_dump_json()
                prompt_tokens = max(1, len(prompt.split()))
                completion_tokens = max(1, len(serialized.split()))
                return instance, LLMResponse(
                    content=serialized,
                    provider=self.provider_name,
                    model=self.model_name,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                    latency_seconds=0.001,
                )

        if self._text_responder:
            raw_json = self._text_responder(prompt, system_prompt)
            parsed = schema.model_validate_json(raw_json)
            return parsed, LLMResponse(
                content=json.dumps(parsed.model_dump(mode="json")),
                provider=self.provider_name,
                model=self.model_name,
                prompt_tokens=max(1, len(prompt.split())),
                completion_tokens=max(1, len(raw_json.split())),
                total_tokens=max(2, len(prompt.split()) + len(raw_json.split())),
                latency_seconds=0.001,
            )

        if self._auto_demo:
            demo_obj = self._build_demo_structured(prompt, schema)
            if demo_obj is not None:
                serialized = demo_obj.model_dump_json()
                prompt_tokens = max(1, len(prompt.split()))
                completion_tokens = max(1, len(serialized.split()))
                return demo_obj, LLMResponse(
                    content=serialized,
                    provider=self.provider_name,
                    model=self.model_name,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                    latency_seconds=0.001,
                )

        raise ProviderConfigurationError(
            f"MockLLMProvider has no registered structured response for {schema.__name__}."
        )

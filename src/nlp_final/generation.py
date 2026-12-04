"""OpenAI-compatible generators over the shared visible evidence contract."""

from __future__ import annotations

import os

from nlp_final.models import Hit, JsonObject, serialize_evidence
from nlp_final.prompts import SYSTEM_PROMPT


class GenerationIncompleteError(ValueError):
    def __init__(self, message: str, *, diagnostics: JsonObject) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


class DeepSeekGenerator:
    def __init__(self, config: JsonObject) -> None:
        from openai import AsyncOpenAI

        self.config = config
        key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise ValueError("Fill DEEPSEEK_API_KEY in the local .env before generation")
        self.client = AsyncOpenAI(
            api_key=key,
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            max_retries=2,
            timeout=90,
        )

    async def generate(self, question: str, hits: list[Hit]) -> tuple[str, JsonObject]:
        context = "\n\n".join(serialize_evidence(hits, include_display_ids=True))
        result = await self.client.chat.completions.create(
            model=self.config["model"],
            temperature=self.config["temperature"],
            max_tokens=self.config["max_tokens"],
            extra_body={"thinking": {"type": self.config["thinking"]}},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Question: {question}\n\nPassages:\n{context}"},
            ],
        )
        finish_reason = result.choices[0].finish_reason if result.choices else None
        usage_record = result.usage.model_dump() if getattr(result, "usage", None) else {}
        diagnostics = {
            "finish_reason": finish_reason,
            "provider_model": getattr(result, "model", None),
            "usage": usage_record,
        }
        if finish_reason != "stop":
            raise GenerationIncompleteError(
                f"Generation incomplete: finish_reason={finish_reason!r}",
                diagnostics=diagnostics,
            )
        if not (result.choices[0].message.content or "").strip():
            raise GenerationIncompleteError(
                "Generation returned an empty answer", diagnostics=diagnostics
            )
        usage_record["provider_model"] = result.model
        return (result.choices[0].message.content or "").strip(), usage_record

    async def aclose(self) -> None:
        await self.client.close()


class QwenGenerator:
    """Qwen through Alibaba Cloud Model Studio's OpenAI-compatible endpoint."""

    def __init__(self, config: JsonObject) -> None:
        from openai import AsyncOpenAI

        self.config = config
        key = os.getenv("DASHSCOPE_API_KEY", "").strip()
        if not key:
            raise ValueError("Fill DASHSCOPE_API_KEY in the local .env before Qwen generation")
        base_url = os.getenv("DASHSCOPE_BASE_URL", "").strip().rstrip("/")
        if not base_url:
            raise ValueError(
                "Fill DASHSCOPE_BASE_URL with the OpenAI-compatible endpoint for the API Key's "
                "region and workspace"
            )
        if not base_url.startswith("https://") or not base_url.endswith("/compatible-mode/v1"):
            raise ValueError(
                "DASHSCOPE_BASE_URL must be an HTTPS OpenAI-compatible endpoint ending in "
                "/compatible-mode/v1"
            )
        self.client = AsyncOpenAI(
            api_key=key,
            base_url=base_url,
            max_retries=2,
            timeout=90,
        )

    async def generate(self, question: str, hits: list[Hit]) -> tuple[str, JsonObject]:
        context = "\n\n".join(serialize_evidence(hits, include_display_ids=True))
        result = await self.client.chat.completions.create(
            model=self.config["model"],
            temperature=self.config["temperature"],
            max_tokens=self.config["max_tokens"],
            extra_body={"enable_thinking": False},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Question: {question}\n\nPassages:\n{context}"},
            ],
        )
        finish_reason = result.choices[0].finish_reason if result.choices else None
        usage_record = result.usage.model_dump() if getattr(result, "usage", None) else {}
        diagnostics = {
            "finish_reason": finish_reason,
            "provider_model": getattr(result, "model", None),
            "usage": usage_record,
        }
        if finish_reason != "stop":
            raise GenerationIncompleteError(
                f"Generation incomplete: finish_reason={finish_reason!r}",
                diagnostics=diagnostics,
            )
        content = (result.choices[0].message.content or "").strip()
        if not content:
            raise GenerationIncompleteError(
                "Generation returned an empty answer", diagnostics=diagnostics
            )
        usage_record.update(
            provider="dashscope",
            provider_model=result.model,
            finish_reason=finish_reason,
        )
        return content, usage_record

    async def aclose(self) -> None:
        await self.client.close()

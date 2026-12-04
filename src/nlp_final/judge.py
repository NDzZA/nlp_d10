"""Version-pinned legacy Ragas adapter and independent Groundedness candidate."""

from __future__ import annotations

import inspect
import json
import math
import os
import re
import sqlite3
import time
from importlib.metadata import version
from typing import Any

from nlp_final.answer_judge import (
    ANSWER_INSTRUCTION,
    ANSWER_PROMPT_VERSION,
    AnswerDecision,
    render_answer_prompt,
)
from nlp_final.config import resolve_path
from nlp_final.io import digest
from nlp_final.models import Hit, JsonObject, serialize_evidence, serialize_scoped_evidence

STATEMENT_EXTRACTION_MINIMAL_V1 = (
    "Preserve the original meaning, specificity, and scope of the answer. "
    "Resolve references only when supported by the answer itself; do not import "
    "question premises or generalize unresolved references."
)
NLI_MINIMAL_V1 = (
    "Respect the declared evidence scope. Evaluate claims about the complete displayed "
    "collection only against COMPLETE_DISPLAY_SET, not CITED_SUBSET; distinguish absence "
    "of information in the evidence from absence of the fact in reality."
)


class JudgeProtocolError(ValueError):
    def __init__(self, message: str, *, diagnostics: JsonObject | None = None) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics or {}


def validate_statements(statements: list[str]) -> None:
    if not statements or any(
        not isinstance(statement, str) or not statement.strip() for statement in statements
    ):
        raise JudgeProtocolError(
            "Empty or invalid extracted statements", diagnostics={"statements": statements}
        )
    normalized = [" ".join(statement.split()).casefold() for statement in statements]
    if len(set(normalized)) != len(normalized):
        raise JudgeProtocolError(
            "Duplicate extracted statements", diagnostics={"statements": statements}
        )


def validate_trace(statements: list[str], raw: list[Any]) -> JsonObject:
    def normalize(s):
        value = " ".join(s.split()).casefold()
        return re.sub(r"\s+([,.;:!?])", r"\1", value)

    validate_statements(statements)
    if len(raw) != len(statements):
        raise JudgeProtocolError("Statement/verdict count mismatch")
    verdicts = []
    for statement, item in zip(statements, raw, strict=True):
        if normalize(item.statement) != normalize(statement):
            raise JudgeProtocolError("Verdict does not match statement")
        if type(item.verdict) not in (int, bool) or item.verdict not in (0, 1):
            raise JudgeProtocolError("Non-binary support verdict")
        verdicts.append(
            {"statement": statement, "verdict": int(item.verdict), "reason": item.reason}
        )
    return {
        "score": sum(v["verdict"] for v in verdicts) / len(verdicts),
        "statements": statements,
        "verdicts": verdicts,
    }


class Judge:
    def __init__(self, config: JsonObject, *, cache_enabled: bool = True) -> None:
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory
        from ragas.metrics.collections import AnswerAccuracy, Faithfulness

        if version("ragas") != config["ragas_version"]:
            raise JudgeProtocolError("Ragas version mismatch")
        self.config = config
        self.cache_enabled = cache_enabled
        self.events: list[JsonObject] = []
        self.api_events: list[JsonObject] = []
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        self.base_url = base_url
        import httpx

        async def record_response(response):
            await response.aread()
            event = {"status_code": response.status_code}
            try:
                payload = response.json()
                event["usage"] = payload.get("usage", {})
                event["model"] = payload.get("model")
            except ValueError:
                event["usage"] = {}
            self.api_events.append(event)

        key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise ValueError("Fill DEEPSEEK_API_KEY in the local .env before scoring")
        self.client = AsyncOpenAI(
            api_key=key,
            base_url=base_url,
            timeout=90,
            max_retries=2,
            http_client=httpx.AsyncClient(event_hooks={"response": [record_response]}),
        )
        llm = llm_factory(
            config["judge_model"],
            client=self.client,
            temperature=config["temperature"],
            max_tokens=config["max_tokens"],
            extra_body={"thinking": {"type": config["thinking"]}},
        )
        self.answer = AnswerAccuracy(llm=llm)
        self.llm = llm
        # Evidence metrics use a separate no-retry transport and no-retry
        # Instructor client. The adapter below owns exactly one extra attempt.
        self.support_client = AsyncOpenAI(
            api_key=key,
            base_url=base_url,
            timeout=90,
            max_retries=0,
            http_client=httpx.AsyncClient(event_hooks={"response": [record_response]}),
        )
        support_llm = llm_factory(
            config["judge_model"],
            client=self.support_client,
            temperature=config["temperature"],
            max_tokens=config["max_tokens"],
            max_retries=0,
            extra_body={"thinking": {"type": config["thinking"]}},
        )
        self.faithful = Faithfulness(llm=support_llm)
        if config.get("evidence_prompt_addendum") == "minimal-v1":
            self.faithful.statement_generator_prompt.instruction = (
                f"{self.faithful.statement_generator_prompt.instruction}\n\n"
                f"{STATEMENT_EXTRACTION_MINIMAL_V1}"
            )
            self.faithful.nli_statement_prompt.instruction = (
                f"{self.faithful.nli_statement_prompt.instruction}\n\n{NLI_MINIMAL_V1}"
            )
        self.db: sqlite3.Connection | None = None
        if cache_enabled:
            cache_path = resolve_path(config["cache"])
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(cache_path, timeout=30)
            self.db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")

    def prompt_config(self) -> JsonObject:
        result = {}
        for metric in (self.answer, self.faithful):
            for name in (
                "judge1_prompt",
                "judge2_prompt",
                "statement_generator_prompt",
                "nli_statement_prompt",
            ):
                prompt = getattr(metric, name, None)
                if prompt is not None:
                    result[name] = {
                        "instruction": prompt.instruction,
                        "examples": [
                            [a.model_dump(mode="json"), b.model_dump(mode="json")]
                            for a, b in prompt.examples
                        ],
                        "input_schema": prompt.input_model.model_json_schema(),
                        "output_schema": prompt.output_model.model_json_schema(),
                        "renderer_source": inspect.getsource(type(prompt).to_string),
                    }
        if self.config.get("answer_mode", "native") == "structured":
            result["structured_answer"] = {
                "instruction": ANSWER_INSTRUCTION,
                "version": ANSWER_PROMPT_VERSION,
                "output_schema": AnswerDecision.model_json_schema(),
                "renderer_source": inspect.getsource(render_answer_prompt),
            }
        return result

    async def score(self, metric: str, inputs: JsonObject) -> JsonObject:
        if metric not in {"answer", "native_answer", "support"}:
            raise ValueError(f"Unknown Judge metric: {metric}")
        key = digest(
            {
                "metric": metric,
                "inputs": inputs,
                "config": self.config,
                "base_url": self.base_url,
                "prompts": self.prompt_config(),
                "adapter": (
                    "v1.5.3-prompt-minimal-1"
                    if self.config.get("evidence_prompt_addendum") == "minimal-v1"
                    else "v1.5.3-engineering-1"
                    if self.config.get("groundedness_question_mode") == "neutral"
                    or self.config.get("evidence_scope_markers")
                    or self.config.get("citation_parser_version") == "v2"
                    else "v1.5.3-ragas-base-1"
                ),
                "native_answer_max_retries": self.answer.max_retries,
            }
        )
        if self.db is not None:
            row = self.db.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
            if row:
                cached = json.loads(row[0])
                if not math.isfinite(cached["score"]) or not 0 <= cached["score"] <= 1:
                    raise JudgeProtocolError("Corrupted cache score")
                if metric == "support":
                    from types import SimpleNamespace

                    validated = validate_trace(
                        cached["statements"],
                        [SimpleNamespace(**verdict) for verdict in cached["verdicts"]],
                    )
                    if validated["score"] != cached["score"]:
                        raise JudgeProtocolError("Corrupted cache support trace")
                if metric == "answer" and self.config.get("answer_mode") == "structured":
                    decision = AnswerDecision.model_validate(cached["decision"])
                    if cached["score"] != float(decision.verdict == "PASS"):
                        raise JudgeProtocolError("Corrupted cached Answer decision")
                self.events.append(
                    {"metric": metric, "cache_key": key, "cached": True, "elapsed_ms": 0}
                )
                return {**cached, "cached": True}
        started = time.perf_counter()
        try:
            if metric == "answer" and self.config.get("answer_mode") == "structured":
                raw = await self.llm.agenerate(render_answer_prompt(inputs), AnswerDecision)
                decision = AnswerDecision.model_validate(raw)
                result = {
                    "score": float(decision.verdict == "PASS"),
                    "decision": decision.model_dump(),
                    "prompt_version": ANSWER_PROMPT_VERSION,
                }
            elif metric in {"answer", "native_answer"}:
                result = await self.answer.ascore(
                    user_input=inputs["question"],
                    response=inputs["response"],
                    reference=inputs["reference"],
                )
                value = float(result.value)
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise JudgeProtocolError("Invalid AnswerAccuracy score")
                result = {"score": value}
            else:
                if not inputs["response"].strip() or not inputs["contexts"]:
                    raise JudgeProtocolError("Empty response or contexts")
                extracted, extraction_attempts = await self._support_stage(
                    lambda: self.faithful._create_statements(inputs["question"], inputs["response"])
                )
                statements = list(extracted)
                validate_statements(statements)
                raw, nli_attempts = await self._support_stage(
                    lambda: self.faithful._create_verdicts(
                        statements, "\n\n".join(inputs["contexts"])
                    )
                )
                try:
                    result = validate_trace(statements, list(raw.statements))
                    result["attempts"] = {
                        "statement_extraction": extraction_attempts,
                        "nli": nli_attempts,
                    }
                except JudgeProtocolError as exc:
                    exc.diagnostics.update(
                        statements=statements,
                        verdicts=[
                            item.model_dump() if hasattr(item, "model_dump") else vars(item)
                            for item in raw.statements
                        ],
                    )
                    raise
            if self.db is not None:
                self.db.execute(
                    "INSERT OR REPLACE INTO cache VALUES (?,?)", (key, json.dumps(result))
                )
                self.db.commit()
            return {**result, "cached": False}
        finally:
            self.events.append(
                {
                    "metric": metric,
                    "cached": False,
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                    "cache_key": key,
                }
            )

    async def accuracy(self, question: str, response: str, reference: str) -> JsonObject:
        return await self.score(
            "answer", {"question": question, "response": response, "reference": reference}
        )

    async def _support_stage(self, operation):
        from instructor.core import (
            AsyncValidationError,
            IncompleteOutputException,
            InstructorRetryException,
            ResponseParsingError,
            ValidationError,
        )
        from openai import APIError

        retryable = (
            APIError,
            AsyncValidationError,
            IncompleteOutputException,
            InstructorRetryException,
            ResponseParsingError,
            ValidationError,
        )
        for attempt in (1, 2):
            try:
                return await operation(), attempt
            except retryable:
                if attempt == 2:
                    raise
        raise AssertionError("unreachable")

    async def support(self, question: str, response: str, contexts: list[str]) -> JsonObject:
        return await self.score(
            "support", {"question": question, "response": response, "contexts": contexts}
        )

    async def groundedness(self, question: str, response: str, hits: list[Hit]) -> JsonObject:
        contexts = (
            serialize_scoped_evidence(hits, displayed_passages=len(hits), complete_display_set=True)
            if self.config.get("evidence_scope_markers")
            else serialize_evidence(hits)
        )
        return await self.support(question, response, contexts)

    async def citation_support(
        self,
        question: str,
        statement: str,
        hits: list[Hit],
        *,
        displayed_passages: int | None = None,
        complete_display_set: bool = False,
    ) -> JsonObject:
        contexts = serialize_evidence(hits)
        if self.config.get("evidence_scope_markers"):
            if displayed_passages is None:
                raise JudgeProtocolError(
                    "Citation evidence scope is missing displayed passage count"
                )
            contexts = serialize_scoped_evidence(
                hits,
                displayed_passages=displayed_passages,
                complete_display_set=complete_display_set,
            )
        return await self.support(question, statement, contexts)

    async def native_accuracy(self, question: str, response: str, reference: str) -> JsonObject:
        return await self.score(
            "native_answer", {"question": question, "response": response, "reference": reference}
        )

    async def aclose(self) -> None:
        if self.db is not None:
            self.db.close()
        await self.client.close()
        await self.support_client.close()

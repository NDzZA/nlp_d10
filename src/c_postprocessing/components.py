"""Bounded postprocessing; no judge, gold answers or new retrieval is available."""

from __future__ import annotations

import re
import time
from copy import deepcopy

from pydantic import BaseModel, ConfigDict, Field

from c_postprocessing import prompts
from c_postprocessing.provider import BudgetExceeded
from nlp_final.citations import has_malformed_citations
from nlp_final.io import digest
from nlp_final.models import Hit, JsonObject, Run, serialize_evidence
from nlp_final.prompts import REFUSAL


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    action: str
    issues: list[str] = Field(max_length=12)
    answer: str = Field(min_length=1)


class Component:
    def __init__(self, provider, stage: str):
        if stage not in {"critic", "repair"}:
            raise ValueError("Unknown C component")
        self.provider = provider
        self.stage = stage

    async def apply(self, question: str, answer: str, hits: list[Hit]):
        if self.stage == "repair" and answer.strip() == REFUSAL:
            return answer, {"action": "SKIP_REFUSAL", "api_calls": 0, "issues": []}
        prompt = prompts.CRITIC if self.stage == "critic" else prompts.REPAIR
        inputs = {
            "question": question,
            "draft": answer,
            "displayed_evidence": serialize_evidence(hits, include_display_ids=True),
        }
        raw, usage = await self.provider.call(prompt, inputs)
        decision = Decision.model_validate(raw)
        allowed = {"KEEP", "ABSTAIN", "REVISE" if self.stage == "critic" else "REPAIR"}
        if decision.action not in allowed:
            raise ValueError("Invalid component action")
        if decision.action == "KEEP" and decision.answer != answer:
            raise ValueError("KEEP changed the input draft")
        if decision.action == "ABSTAIN" and decision.answer != REFUSAL:
            raise ValueError("ABSTAIN must use the exact shared refusal")
        if decision.answer != REFUSAL:
            ids = [int(x) for x in re.findall(r"\[(\d+)\]", decision.answer)]
            valid = {h.display_id for h in hits}
            if set(ids) - valid or has_malformed_citations(decision.answer):
                raise ValueError("Component introduced an invalid citation")
            if self.stage == "repair" and not ids:
                raise ValueError("Repair returned an uncited factual answer")
        return decision.answer, {**decision.model_dump(), **usage}


class Critic(Component):
    def __init__(self, provider):
        super().__init__(provider, "critic")

    async def revise(self, question: str, answer: str, hits: list[Hit]):
        return await self.apply(question, answer, hits)


class CitationRepairer(Component):
    def __init__(self, provider):
        super().__init__(provider, "repair")

    async def repair(self, question: str, answer: str, hits: list[Hit]) -> str:
        revised, _ = await self.apply(question, answer, hits)
        return revised


class PostprocessedSystem:
    """Wrap either a saved A0/B run adapter or a live B RAGSystem.

    Reported end-to-end latency is original upstream latency plus measured C
    stage latency. Replay wall time and incremental HTTP calls are separate.
    Component failure retains the preceding answer and an explicit error trace;
    it does not silently drop the question or mark the whole system successful.
    """

    def __init__(self, upstream, config: JsonObject, *, critic=None, repairer=None):
        self.upstream = upstream
        self.config = config
        self.critic = critic
        self.repairer = repairer

    async def run(self, question_id: str, question: str) -> Run:
        started = time.perf_counter()
        original = await self.upstream.run(question_id, question)
        if original.question_id != question_id or original.question != question:
            raise ValueError("Upstream question identity mismatch")
        run = deepcopy(original)
        draft = run.answer
        trace = {
            "version": prompts.VERSION,
            "draft": draft,
            "stages": {},
            "upstream_config_hash": original.config_hash,
            "upstream_latency_ms": original.latency_ms,
            "latency_method": "saved_upstream_plus_measured_c_stages",
        }
        c_latency = 0.0
        for stage, component in [("critic", self.critic), ("repair", self.repairer)]:
            if component is None or original.trace.get("system_error"):
                continue
            before = time.perf_counter()
            preceding = run.answer
            try:
                run.answer, details = await component.apply(question, preceding, run.hits)
            except BudgetExceeded:
                raise
            except Exception as exc:
                run.answer = preceding
                details = {
                    "action": "ERROR_KEEP_PREVIOUS",
                    "error_type": type(exc).__name__,
                    "error": "Component failed; previous answer retained",
                    "changed": False,
                }
            wall = (time.perf_counter() - before) * 1000
            # Cached ablations reuse the original stage duration, not SQLite lookup time.
            measured = details.get("latency_ms", wall)
            c_latency += measured
            trace["stages"][stage] = {
                **details,
                "input_answer": preceding,
                "output_answer": run.answer,
                "changed": preceding != run.answer,
                "wall_ms": wall,
            }
        trace.update(
            final=run.answer,
            changed=draft != run.answer,
            c_latency_ms=c_latency,
            replay_wall_ms=(time.perf_counter() - started) * 1000,
        )
        run.trace = {**run.trace, "c_postprocessing": trace}
        run.latency_ms = original.latency_ms + c_latency
        run.config_hash = digest(self.config)
        return run


class SavedRuns:
    """This adapter contains only generation Run records, never evaluator results."""

    def __init__(self, rows: list[dict]):
        self.runs = {row["question_id"]: Run.from_dict(row) for row in rows}
        if len(self.runs) != len(rows):
            raise ValueError("Duplicate saved question ID")

    async def run(self, question_id: str, question: str):
        run = self.runs[question_id]
        if run.question != question:
            raise ValueError("Saved question text mismatch")
        return deepcopy(run)

"""Minimal teammate integration: custom system to standard JSONL and manifest.

Copy the adapter pattern into a teammate-owned module. This example intentionally
does not read reference answers or gold evidence inside the system.
"""

from __future__ import annotations

import time

from nlp_final.interfaces import Generator, Reranker, Retriever
from nlp_final.io import digest, read_json
from nlp_final.models import Hit, JsonObject, Run
from nlp_final.team import team_config, write_system_run


class RerankedSystem:
    """Example system that inserts one teammate-owned reranker."""

    def __init__(
        self,
        retriever: Retriever,
        reranker: Reranker,
        generator: Generator,
        config: JsonObject,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator
        self.config = dict(config)

    async def run(self, question_id: str, question: str) -> Run:
        started = time.perf_counter()
        candidates = self.retriever.retrieve(question, self.config["candidate_k"])
        ranked = await self.reranker.rerank(question, candidates, self.config["top_k"])
        hits = [
            Hit(display_id, hit.passage, hit.score)
            for display_id, hit in enumerate(ranked[: self.config["top_k"]], 1)
        ]
        answer, usage = await self.generator.generate(question, hits)
        return Run(
            question_id=question_id,
            question=question,
            answer=answer,
            hits=hits,
            latency_ms=(time.perf_counter() - started) * 1000,
            config_hash=digest(self.config),
            trace={"generation_usage": usage, "component": "reranker"},
        )


async def save_smoke(system: RerankedSystem, config: JsonObject) -> None:
    """Write a fixed Smoke run that the existing evaluator can consume."""
    from nlp_final.config import resolve_path
    from nlp_final.data import load_questions

    questions = load_questions(resolve_path("data/raw/MultiHopRAG.json"))
    splits = read_json(resolve_path("data/splits.json"))
    await write_system_run(
        system,
        questions=questions,
        question_ids=splits["smoke"],
        output="outputs/systems/reranked-v1/smoke.jsonl",
        system_id="reranked-v1",
        config=config,
        split="smoke",
    )


def example_config() -> JsonObject:
    """Use Top-K 10 by default and record any explicit module overrides."""
    return team_config(
        {
            "system": "reranked-v1",
            "candidate_k": 50,
            "reranker": "teammate-model-name",
        }
    )

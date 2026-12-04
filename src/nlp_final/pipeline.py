"""Classical RAG baseline. Other systems may implement the same RAGSystem interface."""

from __future__ import annotations

import time
from copy import deepcopy

from nlp_final.interfaces import Generator, Retriever
from nlp_final.io import digest
from nlp_final.models import Hit, JsonObject, Run


class Pipeline:
    """One retrieval followed by one generation; reference data is never accepted."""

    def __init__(self, retriever: Retriever, generator: Generator, config: JsonObject) -> None:
        self.retriever = retriever
        self.generator = generator
        self.config = dict(config)
        if type(config.get("top_k")) is not int or config["top_k"] <= 0:
            raise ValueError("top_k must be a positive integer")

    async def run(self, question_id: str, question: str) -> Run:
        started = time.perf_counter()
        hits: list[Hit] = []
        timings: dict[str, float] = {}
        trace: JsonObject = {"stage_latency_ms": timings}
        stage, stage_started = "retrieval", started
        try:
            hits = self.retriever.retrieve(question, self.config["top_k"])
            if len({hit.passage.id for hit in hits}) != len(hits):
                raise ValueError("Retriever returned duplicate passages")
            hits = [
                Hit(index, hit.passage, hit.score)
                for index, hit in enumerate(hits[: self.config["top_k"]], 1)
            ]
            timings[stage] = (time.perf_counter() - stage_started) * 1000
            stage, stage_started = "generation", time.perf_counter()
            answer, trace["generation_usage"] = await self.generator.generate(
                question, deepcopy(hits)
            )
            timings[stage] = (time.perf_counter() - stage_started) * 1000
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Final answer must be a nonempty string")
        except Exception as exc:
            answer = ""
            timings[stage] = (time.perf_counter() - stage_started) * 1000
            trace["system_error"] = {
                "stage": stage,
                "type": type(exc).__name__,
                "message": str(exc),
                "diagnostics": getattr(exc, "diagnostics", {}),
            }
        return Run(
            question_id,
            question,
            answer,
            hits,
            (time.perf_counter() - started) * 1000,
            digest(self.config),
            trace,
        )

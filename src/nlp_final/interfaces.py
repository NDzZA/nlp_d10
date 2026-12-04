"""Dependency boundaries for teammate components. Gold data is excluded."""

from typing import Protocol

from nlp_final.models import Hit, JsonObject, Run


class RAGSystem(Protocol):
    async def run(self, question_id: str, question: str) -> Run: ...


class Retriever(Protocol):
    def retrieve(self, question: str, top_k: int) -> list[Hit]: ...


class Generator(Protocol):
    async def generate(self, question: str, hits: list[Hit]) -> tuple[str, JsonObject]: ...


class Planner(Protocol):
    async def plan(self, question: str) -> list[str]: ...


class Reranker(Protocol):
    async def rerank(self, question: str, hits: list[Hit], top_k: int) -> list[Hit]: ...


class Critic(Protocol):
    async def revise(
        self, question: str, answer: str, hits: list[Hit]
    ) -> tuple[str, JsonObject]: ...


class CitationRepairer(Protocol):
    async def repair(self, question: str, answer: str, hits: list[Hit]) -> str: ...


class JudgeBackend(Protocol):
    async def accuracy(self, question: str, response: str, reference: str) -> JsonObject: ...
    async def native_accuracy(self, question: str, response: str, reference: str) -> JsonObject: ...
    async def support(self, question: str, response: str, contexts: list[str]) -> JsonObject: ...
    async def groundedness(self, question: str, response: str, hits: list[Hit]) -> JsonObject: ...
    async def citation_support(
        self,
        question: str,
        statement: str,
        hits: list[Hit],
        *,
        displayed_passages: int | None = None,
        complete_display_set: bool = False,
    ) -> JsonObject: ...

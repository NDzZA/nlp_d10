"""Stable records shared by baseline, agent components and evaluation."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

JsonObject = dict[str, Any]


@dataclass(frozen=True)
class Passage:
    id: str
    text: str
    title: str = ""
    metadata: JsonObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not all(
            isinstance(value, str) for value in (self.id, self.text, self.title)
        ) or not isinstance(self.metadata, dict):
            raise ValueError("Passage requires string fields and metadata object")
        if not self.id.strip() or not self.text.strip():
            raise ValueError("Passage id and text must be nonempty")

    def visible_text(self) -> str:
        metadata = {
            key: self.metadata[key] for key in ("source", "published_at") if key in self.metadata
        }
        return f"Title: {self.title}\nMetadata: {json.dumps(metadata)}\n{self.text}"


@dataclass(frozen=True)
class Hit:
    display_id: int
    passage: Passage
    score: float

    def __post_init__(self) -> None:
        if not isinstance(self.passage, Passage):
            raise ValueError("Hit requires a Passage")
        if type(self.display_id) is not int or self.display_id < 1:
            raise ValueError("Display IDs must be positive integers")
        if not math.isfinite(self.score):
            raise ValueError("Retrieval scores must be finite")


def serialize_evidence(hits: list[Hit], *, include_display_ids: bool = False) -> list[str]:
    """Serialize displayed evidence once for generation and evidence metrics.

    Generation needs display IDs so the model can cite passages. Evidence judges
    receive the same ordered title/metadata/content blocks without citation IDs.
    """
    return [
        (f"[{hit.display_id}]\n" if include_display_ids else "") + hit.passage.visible_text()
        for hit in hits
    ]


def evidence_scope_marker(
    *, included_passages: int, displayed_passages: int, complete_display_set: bool
) -> str:
    """Return protocol metadata about evidence coverage, without adding evidence facts."""
    if (
        type(included_passages) is not int
        or type(displayed_passages) is not int
        or included_passages < 0
        or displayed_passages < 0
        or included_passages > displayed_passages
        or complete_display_set != (included_passages == displayed_passages)
    ):
        raise ValueError("Invalid evidence scope")
    scope = "COMPLETE_DISPLAY_SET" if complete_display_set else "CITED_SUBSET"
    return (
        "Evidence scope (protocol metadata, not evidence): "
        f"{scope}; included_passages={included_passages}; "
        f"displayed_passages={displayed_passages}."
    )


def serialize_scoped_evidence(
    hits: list[Hit], *, displayed_passages: int, complete_display_set: bool
) -> list[str]:
    """Serialize evidence plus a fact-free marker describing the visible evidence scope."""
    return [
        evidence_scope_marker(
            included_passages=len(hits),
            displayed_passages=displayed_passages,
            complete_display_set=complete_display_set,
        ),
        *serialize_evidence(hits),
    ]


@dataclass
class Run:
    question_id: str
    question: str
    answer: str
    hits: list[Hit]
    latency_ms: float
    config_hash: str
    trace: JsonObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not all(
            isinstance(value, str)
            for value in (self.question_id, self.question, self.answer, self.config_hash)
        ):
            raise ValueError("Run identity, answer and config_hash must be strings")
        if (
            not isinstance(self.trace, dict)
            or not isinstance(self.hits, list)
            or any(not isinstance(hit, Hit) for hit in self.hits)
        ):
            raise ValueError("Invalid Run trace or evidence list")
        if not self.question_id or not self.question.strip():
            raise ValueError("Run requires question_id and question")
        if not math.isfinite(self.latency_ms) or self.latency_ms < 0:
            raise ValueError("Latency must be finite and nonnegative")
        ids = [hit.display_id for hit in self.hits]
        passage_ids = [hit.passage.id for hit in self.hits]
        if len(ids) != len(set(ids)) or len(passage_ids) != len(set(passage_ids)):
            raise ValueError("Run contains duplicate display/passage IDs")

    def to_dict(self) -> JsonObject:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: JsonObject) -> Run:
        return cls(
            **{
                **row,
                "hits": [
                    Hit(hit["display_id"], Passage(**hit["passage"]), hit["score"])
                    for hit in row["hits"]
                ],
            }
        )

"""Shared run writer for teammate systems that implement the public RAG contract."""

from __future__ import annotations

import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from nlp_final.config import PROJECT_ROOT, load_config, resolve_path
from nlp_final.interfaces import RAGSystem
from nlp_final.io import PathLike, digest, read_json, read_rows, write_json
from nlp_final.models import JsonObject, Run

_SYSTEM_ID = re.compile(r"^[a-z0-9]+(?:[-_][a-z0-9]+)*$")
_RESERVED_MANIFEST_KEYS = {
    "status",
    "system_id",
    "created_at",
    "question_ids",
    "config",
    "config_hash",
    "run_hash",
    "split",
    "split_hash",
}
SplitName = Literal["smoke", "dev", "test"]


def team_config(module_config: JsonObject) -> JsonObject:
    """Start from the Top-K 10 baseline and apply explicit module overrides."""
    if not isinstance(module_config, dict) or not module_config:
        raise ValueError("module_config must be a nonempty JSON object")
    if "baseline_config_hash" in module_config:
        raise ValueError("baseline_config_hash is managed by team_config")
    baseline = load_config("configs/baseline.yaml")
    return {
        **baseline,
        **module_config,
        "baseline_config_hash": digest(baseline),
    }


def _frozen_split_manifest() -> JsonObject:
    return read_json(PROJECT_ROOT / "data/splits.json")


async def write_system_run(
    system: RAGSystem,
    *,
    questions: list[JsonObject],
    question_ids: list[str],
    output: PathLike,
    system_id: str,
    config: JsonObject,
    split: SplitName,
    metadata: JsonObject | None = None,
) -> Path:
    """Run a teammate system and write evaluator-compatible JSONL plus a manifest.

    Only the question ID and question text are passed to the system. Reference
    answers and gold evidence remain in the question rows for the evaluator and
    are deliberately excluded from the RAGSystem boundary.
    """
    if not _SYSTEM_ID.fullmatch(system_id):
        raise ValueError("system_id must be a lowercase slug")
    if not question_ids or len(question_ids) != len(set(question_ids)):
        raise ValueError("question_ids must be nonempty and unique")
    if not isinstance(config, dict) or not config:
        raise ValueError("config must be a nonempty JSON object")
    splits = _frozen_split_manifest()
    if split not in {"smoke", "dev", "test"} or question_ids != splits.get(split):
        raise ValueError("question_ids must exactly match the frozen split and order")
    metadata = dict(metadata or {})
    if _RESERVED_MANIFEST_KEYS & metadata.keys():
        raise ValueError("metadata cannot replace reserved manifest fields")

    by_id = {row.get("id"): row for row in questions}
    if len(by_id) != len(questions) or any(
        question_id not in by_id for question_id in question_ids
    ):
        raise ValueError("questions must contain every selected unique ID")
    if any(
        not isinstance(by_id[question_id].get("query"), str)
        or not by_id[question_id]["query"].strip()
        for question_id in question_ids
    ):
        raise ValueError("Every selected question must have nonempty query text")

    target = resolve_path(output)
    manifest_path = target.with_suffix(".manifest.json")
    if target.exists() or manifest_path.exists() or target.with_suffix(".summary.json").exists():
        raise ValueError(f"Refusing to overwrite run artifacts: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)

    config_hash = digest(config)
    record: JsonObject = {
        "status": "running",
        "system_id": system_id,
        "created_at": datetime.now(UTC).isoformat(),
        "question_ids": question_ids,
        "config": config,
        "config_hash": config_hash,
        "split": split,
        "split_hash": digest(splits),
        **metadata,
    }
    write_json(manifest_path, record)

    with target.open("x", encoding="utf-8") as handle:
        for question_id in question_ids:
            question = by_id[question_id]["query"]
            started = time.perf_counter()
            try:
                result = await system.run(question_id, question)
            except Exception as exc:
                result = Run(
                    question_id=question_id,
                    question=question,
                    answer="",
                    hits=[],
                    latency_ms=(time.perf_counter() - started) * 1000,
                    config_hash=config_hash,
                    trace={
                        "system_error": {
                            "stage": "system",
                            "type": type(exc).__name__,
                            "message": "RAGSystem.run failed; inspect local component logs",
                        }
                    },
                )
            if not isinstance(result, Run):
                raise TypeError("RAGSystem.run must return nlp_final.models.Run")
            if result.question_id != question_id or result.question != question:
                raise ValueError("RAGSystem changed the selected question identity or order")
            if result.config_hash != config_hash:
                raise ValueError("Run.config_hash does not match the declared system config")
            handle.write(json.dumps(result.to_dict(), ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()

    rows = read_rows(target)
    record.update(status="completed", run_hash=digest(rows))
    write_json(manifest_path, record)
    return target

"""MultiHop-RAG loading, deterministic chunking and fixed split validation."""

from __future__ import annotations

from collections import defaultdict
from random import Random
from typing import Any

from nlp_final.io import PathLike, digest, read_json
from nlp_final.models import JsonObject, Passage

QUESTION_TYPES = {"inference_query", "comparison_query", "temporal_query", "null_query"}
SPLIT_SIZES = {"smoke": 20, "dev": 180, "test": 300}
EXTENDED_SPLIT_SIZES = {"smoke": 20, "dev": 180, "test": 600}


def load_questions(path: PathLike) -> list[JsonObject]:
    rows = read_json(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Questions must be a nonempty JSON array")
    result = []
    seen = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Question row {index} must be an object")
        query, answer, kind = row.get("query"), row.get("answer"), row.get("question_type")
        if not isinstance(query, str) or not query.strip() or query in seen:
            raise ValueError(f"Empty, invalid or duplicate query at row {index}")
        if not isinstance(answer, str) or not answer.strip() or kind not in QUESTION_TYPES:
            raise ValueError(f"Invalid reference/type at question row {index}")
        evidence = row.get("evidence_list")
        if not isinstance(evidence, list) or any(
            not isinstance(e, dict) or not str(e.get("title", "")).strip() for e in evidence
        ):
            raise ValueError(f"Invalid gold mapping at question row {index}")
        if kind != "null_query" and not evidence:
            raise ValueError(f"Answerable row {index} has no gold evidence; inspect mapping")
        seen.add(query)
        result.append(
            {**row, "id": f"q-{index:04d}-{digest(query)[:10]}", "answerable": kind != "null_query"}
        )
    return result


def load_chunked_corpus(
    path: PathLike,
    tokenizer: Any,
    chunk_tokens: int = 256,
    overlap_tokens: int = 32,
) -> list[Passage]:
    """Split corpus text with the same tokenizer used by the embedding model."""
    if not 0 <= overlap_tokens < chunk_tokens:
        raise ValueError("Require 0 <= overlap_tokens < chunk_tokens")
    if not callable(getattr(tokenizer, "encode", None)) or not callable(
        getattr(tokenizer, "decode", None)
    ):
        raise TypeError("Tokenizer must provide encode() and decode()")
    rows = read_json(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Corpus must be a nonempty JSON array")
    result = []
    for index, row in enumerate(rows):
        text = row.get("body") or row.get("text") or row.get("content")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Corpus row {index} has no text")
        token_ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
        if not token_ids:
            raise ValueError(f"Corpus row {index} produced no tokens")
        for start in range(0, len(token_ids), chunk_tokens - overlap_tokens):
            end = min(start + chunk_tokens, len(token_ids))
            chunk_text = tokenizer.decode(
                token_ids[start:end],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            ).strip()
            if not chunk_text:
                raise ValueError(f"Corpus row {index} produced an empty decoded chunk")
            result.append(
                Passage(
                    f"doc-{index}-c{start}",
                    chunk_text,
                    row.get("title", ""),
                    {
                        **{
                            key: value
                            for key, value in row.items()
                            if key not in {"body", "text", "content"}
                        },
                        "chunk_token_start": start,
                        "chunk_token_end": end,
                    },
                )
            )
            if end >= len(token_ids):
                break
    return result


def create_splits(
    rows: list[JsonObject], sizes: tuple[int, int, int] = (20, 180, 300), seed: int = 20261127
) -> JsonObject:
    if len(sizes) != 3 or any(type(size) is not int or size <= 0 for size in sizes):
        raise ValueError("Provide three positive integer split sizes")
    ids = [row["id"] for row in rows]
    if len(rows) < sum(sizes) or len(set(ids)) != len(ids):
        raise ValueError("Insufficient questions or duplicate IDs")
    rng = Random(seed)
    buckets: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        buckets[row["question_type"]].append(row["id"])
    for name in sorted(buckets):
        rng.shuffle(buckets[name])
    result: JsonObject = {"seed": seed, "dataset_hash": digest(rows), "version": "splits-v1"}
    for name, size in zip(SPLIT_SIZES, sizes, strict=True):
        total = sum(map(len, buckets.values()))
        quotas = {key: size * len(bucket) / total for key, bucket in buckets.items()}
        counts = {key: int(value) for key, value in quotas.items()}
        for key in sorted(quotas, key=lambda key: (-(quotas[key] - counts[key]), key))[
            : size - sum(counts.values())
        ]:
            counts[key] += 1
        selected = []
        for key in sorted(counts):
            selected.extend(buckets[key].pop() for _ in range(counts[key]))
        rng.shuffle(selected)
        result[name] = selected
    return result


def extend_test_split(
    rows: list[JsonObject],
    original: JsonObject,
    *,
    excluded_ids: set[str],
    seed: int,
) -> JsonObject:
    """Append 300 unseen, stratified Test IDs while preserving the original partition."""
    validate_splits(original, rows)
    if original["version"] != "splits-v1":
        raise ValueError("Test extension requires the original 300-question split")
    known_ids = {row["id"] for row in rows}
    reserved = set(original["smoke"] + original["dev"] + original["test"])
    if excluded_ids - known_ids or excluded_ids & reserved:
        raise ValueError("Historical exclusions must be known and outside the original splits")

    population = defaultdict(int)
    original_counts = defaultdict(int)
    buckets: dict[str, list[str]] = defaultdict(list)
    original_test = set(original["test"])
    for row in rows:
        kind, question_id = row["question_type"], row["id"]
        population[kind] += 1
        if question_id in original_test:
            original_counts[kind] += 1
        if question_id not in reserved and question_id not in excluded_ids:
            buckets[kind].append(question_id)

    target_size = EXTENDED_SPLIT_SIZES["test"]
    quotas = {kind: target_size * count / len(rows) for kind, count in population.items()}
    target_counts = {kind: int(value) for kind, value in quotas.items()}
    for kind in sorted(quotas, key=lambda key: (-(quotas[key] - target_counts[key]), key))[
        : target_size - sum(target_counts.values())
    ]:
        target_counts[kind] += 1
    extension_counts = {kind: target_counts[kind] - original_counts[kind] for kind in target_counts}
    if any(count < 0 or count > len(buckets[kind]) for kind, count in extension_counts.items()):
        raise ValueError("Insufficient eligible questions for the target Test strata")

    rng = Random(seed)
    extension = []
    for kind in sorted(extension_counts):
        rng.shuffle(buckets[kind])
        extension.extend(buckets[kind][: extension_counts[kind]])
    rng.shuffle(extension)
    if len(extension) != 300:
        raise ValueError("Test extension must add exactly 300 questions")
    result = {
        **original,
        "version": "splits-v2-test600",
        "test": original["test"] + extension,
        "test_extension": {
            "seed": seed,
            "parent_split_hash": digest(original),
            "original_test_hash": digest(original["test"]),
            "extension_hash": digest(extension),
            "historical_excluded_question_ids": sorted(excluded_ids),
            "population_strata": dict(sorted(population.items())),
            "original_test_strata": dict(sorted(original_counts.items())),
            "extension_strata": dict(sorted(extension_counts.items())),
            "final_test_strata": dict(sorted(target_counts.items())),
        },
    }
    validate_splits(result, rows)
    return result


def validate_splits(manifest: JsonObject, rows: list[JsonObject]) -> None:
    version = manifest.get("version")
    if version not in {"splits-v1", "splits-v2-test600"} or manifest.get("dataset_hash") != digest(
        rows
    ):
        raise ValueError("Split version/dataset hash mismatch")
    sizes = SPLIT_SIZES if version == "splits-v1" else EXTENDED_SPLIT_SIZES
    all_ids = []
    for name, size in sizes.items():
        selected = manifest.get(name)
        if not isinstance(selected, list) or len(selected) != size:
            raise ValueError(f"Expected fixed {name} size {size}")
        all_ids.extend(selected)
    if len(set(all_ids)) != len(all_ids) or set(all_ids) - {row["id"] for row in rows}:
        raise ValueError("Overlapping, duplicate or unknown split IDs")
    if version == "splits-v2-test600":
        extension = manifest.get("test_extension")
        if not isinstance(extension, dict):
            raise ValueError("Missing Test extension provenance")
        historical = extension.get("historical_excluded_question_ids")
        if (
            not isinstance(historical, list)
            or historical != sorted(set(historical))
            or set(historical) - {row["id"] for row in rows}
            or set(historical) & set(all_ids)
            or extension.get("original_test_hash") != digest(manifest["test"][:300])
            or extension.get("extension_hash") != digest(manifest["test"][300:])
            or not isinstance(extension.get("seed"), int)
        ):
            raise ValueError("Invalid Test extension provenance or historical exclusions")
        actual_counts = defaultdict(int)
        kind_by_id = {row["id"]: row["question_type"] for row in rows}
        for question_id in manifest["test"]:
            actual_counts[kind_by_id[question_id]] += 1
        if extension.get("final_test_strata") != dict(sorted(actual_counts.items())):
            raise ValueError("Test stratum counts do not match the manifest")

"""Explicit CLI stages: split, index, generate, evaluate. No implicit paid execution."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import time
from copy import deepcopy
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from dotenv import load_dotenv

from nlp_final.config import PROJECT_ROOT, load_config, resolve_path
from nlp_final.data import create_splits, load_chunked_corpus, load_questions, validate_splits
from nlp_final.evaluation import evaluate, summary
from nlp_final.generation import DeepSeekGenerator, QwenGenerator
from nlp_final.io import digest, file_digest, read_json, read_rows, write_json
from nlp_final.judge import Judge
from nlp_final.models import JsonObject, Run
from nlp_final.pipeline import Pipeline
from nlp_final.prompts import PROMPT_VERSION, SYSTEM_PROMPT
from nlp_final.retrieval import BGERetriever


def manifest(config: JsonObject) -> JsonObject:
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "config": config,
        "config_hash": digest(config),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {
            package: version(package)
            for package in (
                "nlp-final",
                "ragas",
                "openai",
                "sentence-transformers",
                "faiss-cpu",
                "torch",
            )
        },
        "generation_prompt_version": PROMPT_VERSION,
        "generation_prompt_hash": digest(SYSTEM_PROMPT),
    }


def require_new_output(path: Path) -> None:
    if (
        path.exists()
        or path.with_suffix(".manifest.json").exists()
        or path.with_suffix(".summary.json").exists()
    ):
        raise ValueError(f"Refusing to overwrite run artifacts: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)


def validate_index(config: JsonObject) -> JsonObject:
    index = resolve_path(config["index"])
    record = read_json(index / "manifest.json")
    old = record["config"]
    for key in ("embedding", "chunk_tokens", "overlap_tokens"):
        if old.get(key) != config[key]:
            raise ValueError(f"Index/config mismatch: {key}")
    if record["corpus_hash"] != file_digest(resolve_path(config["corpus"])):
        raise ValueError("Corpus changed since index construction")
    if record["index_hash"] != file_digest(index / "index.faiss") or record[
        "metadata_hash"
    ] != file_digest(index / "metadata.json"):
        raise ValueError("Index files changed since construction")
    return record


async def execute(args: argparse.Namespace) -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    config = load_config(
        args.config
        or ("configs/evaluation.yaml" if args.action == "evaluate" else "configs/baseline.yaml"),
        evaluation=args.action == "evaluate",
    )
    if args.action == "split":
        target = resolve_path(config["splits"])
        if target.exists():
            raise ValueError("Split manifest already exists; preserve the fixed partition")
        write_json(
            target,
            create_splits(load_questions(resolve_path(config["questions"])), seed=config["seed"]),
        )
        print(f"Created {target}")
    elif args.action == "index":
        target = resolve_path(config["index"])
        if target.exists():
            raise ValueError("Index directory already exists; configure a new directory")
        retriever = BGERetriever(
            config["embedding"], batch_size=config["batch_size"], device=config["device"]
        )
        retriever.build(
            load_chunked_corpus(
                resolve_path(config["corpus"]),
                retriever.tokenizer(),
                config["chunk_tokens"],
                config["overlap_tokens"],
            )
        )
        retriever.save(target)
        write_json(
            target / "manifest.json",
            {
                **manifest(config),
                "corpus_hash": file_digest(resolve_path(config["corpus"])),
                "index_hash": file_digest(target / "index.faiss"),
                "metadata_hash": file_digest(target / "metadata.json"),
            },
        )
        print(f"Built {target}")
    elif args.action == "generate":
        await generate_run(args, config)
    elif args.action == "probe":
        await probe_generator(args, config)
    else:
        await evaluate_run(args, config)


def generator_for(config: JsonObject):
    provider = config.get("provider", "deepseek")
    if provider == "deepseek":
        return DeepSeekGenerator(config)
    if provider == "dashscope":
        return QwenGenerator(config)
    raise ValueError(f"Unsupported generation provider: {provider}")


async def probe_generator(args: argparse.Namespace, config: JsonObject) -> None:
    """Make one minimal paid request and save a secret-free connectivity record."""
    if not args.confirm_api_calls:
        raise ValueError("Paid API calls require --confirm-api-calls")
    if not args.output:
        raise ValueError("probe requires --output")
    target = resolve_path(args.output)
    require_new_output(target)
    started = time.perf_counter()
    generator = None
    record = {
        **manifest(config),
        "status": "running",
        "provider": config.get("provider", "deepseek"),
        "model": config["model"],
    }
    write_json(target, record)
    try:
        generator = generator_for(config)
        answer, usage = await generator.generate(
            "This is an API connectivity check. Reply with exactly OK.", []
        )
        record.update(
            status="completed",
            elapsed_ms=(time.perf_counter() - started) * 1000,
            response=answer,
            usage=usage,
        )
        write_json(target, record)
    except Exception as exc:
        message = str(exc)
        for name in ("DASHSCOPE_API_KEY", "DEEPSEEK_API_KEY"):
            secret = os.getenv(name, "").strip()
            if secret:
                message = message.replace(secret, "[REDACTED]")
        record.update(
            status="failed",
            elapsed_ms=(time.perf_counter() - started) * 1000,
            error={"type": type(exc).__name__, "message": message},
        )
        write_json(target, record)
        raise ValueError(f"Generator connectivity probe failed; see {target}") from None
    finally:
        if generator is not None:
            await generator.aclose()


async def generate_run(args: argparse.Namespace, config: JsonObject) -> None:
    if not args.confirm_api_calls:
        raise ValueError("Paid API calls require --confirm-api-calls")
    rows = load_questions(resolve_path(config["questions"]))
    partition = read_json(resolve_path(config["splits"]))
    validate_splits(partition, rows)
    index_manifest = validate_index(config)
    selected = {row["id"]: row for row in rows}
    split_name = args.split or "smoke"
    selected_ids = partition[split_name]
    selection_record = None
    if args.selection:
        selection_record = read_json(resolve_path(args.selection))
        excluded = set(partition["smoke"] + partition["dev"] + partition["test"])
        selected_ids = selection_record["question_ids"]
        if (
            selection_record.get("purpose") != "acceptance"
            or selection_record.get("dataset_hash") != digest(rows)
            or selection_record.get("partition_hash") != digest(partition)
        ):
            raise ValueError("Independent selection manifest does not match the dataset/partition")
        if (
            not selected_ids
            or len(set(selected_ids)) != len(selected_ids)
            or set(selected_ids) & excluded
            or set(selected_ids) - selected.keys()
        ):
            raise ValueError("Invalid independent acceptance IDs")
        split_name = "acceptance"
    target = resolve_path(args.output or f"{config['output']}/{split_name}.jsonl")
    require_new_output(target)
    reused_source = None
    if getattr(args, "reuse_evidence_from", None):
        reused_path = resolve_path(args.reuse_evidence_from)
        reused_rows = read_rows(reused_path)
        reused_manifest_path = reused_path.with_suffix(".manifest.json")
        reused_manifest = read_json(reused_manifest_path)
        reused_runs = [Run.from_dict(row) for row in reused_rows]
        if (
            reused_manifest.get("status") != "completed"
            or reused_manifest.get("question_ids") != selected_ids
            or reused_manifest.get("run_hash") != digest(reused_rows)
            or reused_manifest.get("index_manifest_hash") != digest(index_manifest)
            or [run.question_id for run in reused_runs] != selected_ids
        ):
            raise ValueError("Reusable evidence run is incomplete or has different provenance")
        source_config = reused_manifest["config"]
        for key in (
            "questions",
            "corpus",
            "splits",
            "index",
            "embedding",
            "chunk_tokens",
            "overlap_tokens",
            "top_k",
        ):
            if source_config.get(key) != config.get(key):
                raise ValueError(f"Reusable evidence config mismatch: {key}")
        evidence_by_question = {run.question: run.hits for run in reused_runs}
        if len(evidence_by_question) != len(reused_runs):
            raise ValueError("Reusable evidence run contains duplicate question text")

        class FixedEvidenceRetriever:
            def retrieve(self, question: str, top_k: int):
                hits = evidence_by_question.get(question)
                if hits is None or len(hits) < top_k:
                    raise ValueError("Reusable evidence is missing the requested Top-K")
                return deepcopy(hits[:top_k])

        retriever = FixedEvidenceRetriever()
        reused_source = {
            "path": str(reused_path),
            "manifest_hash": digest(reused_manifest),
            "run_hash": reused_manifest["run_hash"],
        }
    else:
        retriever = BGERetriever.load(
            resolve_path(config["index"]), batch_size=config["batch_size"], device=config["device"]
        )
        # Load the encoder before timing online queries; no cold-start model download in latency.
        retriever.encoder()
    generator = generator_for(config)
    pipeline = Pipeline(retriever, generator, config)
    record = {
        **manifest(config),
        "status": "running",
        "split": split_name,
        "split_hash": digest(partition),
        "question_ids": selected_ids,
        "selection_hash": digest(selection_record) if selection_record else None,
        "index_manifest_hash": digest(index_manifest),
        "retrieval_reuse": reused_source,
    }
    write_json(target.with_suffix(".manifest.json"), record)
    try:
        with target.open("x", encoding="utf-8") as handle:
            for question_id in selected_ids:
                row = selected[question_id]
                result = await pipeline.run(question_id, row["query"])
                handle.write(json.dumps(result.to_dict(), allow_nan=False) + "\n")
                handle.flush()
                print(question_id)
        record.update(status="completed", run_hash=digest(read_rows(target)))
        write_json(target.with_suffix(".manifest.json"), record)
    finally:
        await generator.aclose()


async def evaluate_run(args: argparse.Namespace, config: JsonObject) -> None:
    if not args.confirm_api_calls:
        raise ValueError("Paid API calls require --confirm-api-calls")
    source_path = resolve_path(args.runs)
    source = read_rows(source_path)
    runs = [Run.from_dict(row) for row in source]
    examples = {row["id"]: row for row in load_questions(resolve_path(args.questions))}
    ids = [run.question_id for run in runs]
    if not ids or len(ids) != len(set(ids)) or any(qid not in examples for qid in ids):
        raise ValueError("Empty, duplicate or unknown run IDs")
    for run in runs:
        if run.question != examples[run.question_id]["query"]:
            raise ValueError("Run question differs from dataset")
    source_manifest_path = source_path.with_suffix(".manifest.json")
    legacy_source = False
    if source_manifest_path.exists():
        source_manifest = read_json(source_manifest_path)
        if (
            source_manifest.get("status") != "completed"
            or ids != source_manifest["question_ids"]
            or source_manifest.get("run_hash") != digest(source)
        ):
            raise ValueError("Generation manifest does not match a complete saved run")
    elif getattr(args, "allow_legacy_runs", False):
        legacy_source = True
        source_manifest = {
            "status": "legacy_unmanifested",
            "question_ids": ids,
            "run_hash": digest(source),
            "source_path": str(source_path),
            "warning": "Original generation manifest is unavailable; development comparison only",
        }
    else:
        raise ValueError(
            f"Missing generation manifest: {source_manifest_path}. "
            "Use --allow-legacy-runs only for development comparison of historical handoff data"
        )
    if args.split:
        partition = read_json(resolve_path(args.splits))
        validate_splits(partition, list(examples.values()))
        if ids != partition[args.split]:
            raise ValueError("Saved run is not the requested complete split")
    target = resolve_path(args.output)
    require_new_output(target)
    judge = Judge(config, cache_enabled=not args.disable_cache)
    results = []
    record = {
        **manifest(config),
        "status": "running",
        "question_ids": ids,
        "run_hash": digest(source),
        "source_manifest_hash": digest(source_manifest),
        "source_provenance": "legacy_unmanifested" if legacy_source else "verified_manifest",
        "judge_prompt_hash": digest(judge.prompt_config()),
        "cache_enabled": not args.disable_cache,
    }
    write_json(target.with_suffix(".manifest.json"), record)
    try:
        with target.open("x", encoding="utf-8") as handle:
            for run in runs:
                result = await evaluate(examples[run.question_id], run, judge, config)
                results.append(result)
                handle.write(json.dumps(result, allow_nan=False) + "\n")
                handle.flush()
        record["status"] = "completed"
        write_json(
            target.with_suffix(".summary.json"),
            {
                **summary(results),
                "manifest": record,
                "status": "completed",
                "cache_enabled": not args.disable_cache,
                "run_hash": digest(source),
                "evaluation_hash": digest(results),
                "judge_events": judge.events,
                "api_events": judge.api_events,
                "judge_prompt_hash": digest(judge.prompt_config()),
            },
        )
        write_json(target.with_suffix(".manifest.json"), record)
    finally:
        await judge.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="D10 baseline and evidence-isolated evaluator")
    parser.add_argument("action", choices=("split", "index", "probe", "generate", "evaluate"))
    parser.add_argument("--config")
    parser.add_argument("--split", choices=("smoke", "dev", "test"))
    parser.add_argument("--splits", default="data/splits.json")
    parser.add_argument("--selection", help="Pre-fixed independent acceptance selection manifest")
    parser.add_argument(
        "--reuse-evidence-from",
        help="Completed generation JSONL whose identical saved hits must be reused",
    )
    parser.add_argument("--questions", default="data/raw/MultiHopRAG.json")
    parser.add_argument("--runs")
    parser.add_argument("--output")
    parser.add_argument("--disable-cache", action="store_true")
    parser.add_argument(
        "--allow-legacy-runs",
        action="store_true",
        help="Evaluate historical JSONL without its deleted manifest; development comparison only",
    )
    parser.add_argument("--confirm-api-calls", action="store_true")
    args = parser.parse_args()
    if args.selection and (args.action != "generate" or args.split):
        parser.error("--selection is only for generation and cannot be combined with --split")
    if args.reuse_evidence_from and args.action != "generate":
        parser.error("--reuse-evidence-from is only valid for generate")
    if args.action == "evaluate" and (not args.runs or not args.output):
        parser.error("evaluate requires --runs and --output")
    if args.action == "probe" and not args.output:
        parser.error("probe requires --output")
    try:
        asyncio.run(execute(args))
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()

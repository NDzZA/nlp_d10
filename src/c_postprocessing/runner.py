"""Generate/evaluate C ablations using frozen, verified saved upstream runs.

Run as python -m c_postprocessing.runner. No embeddings, FAISS or GPU needed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from dotenv import load_dotenv

from c_postprocessing import prompts
from c_postprocessing.components import CitationRepairer, Critic, PostprocessedSystem, SavedRuns
from c_postprocessing.provider import Budget, BudgetExceeded, QwenJSON
from nlp_final.config import PROJECT_ROOT, load_config
from nlp_final.data import load_questions
from nlp_final.evaluation import evaluate, summary
from nlp_final.freeze import verify_freeze
from nlp_final.io import digest, file_digest, read_json, read_rows, write_json
from nlp_final.judge import Judge
from nlp_final.models import Run
from nlp_final.prompts import SYSTEM_PROMPT
from nlp_final.team import team_config, write_system_run

VARIANTS = {"c0": (False, False), "c1": (True, False), "c2": (False, True), "c3": (True, True)}


def checked_source(path: Path, split: str):
    rows = read_rows(path)
    manifest = read_json(path.with_suffix(".manifest.json"))
    splits = read_json(PROJECT_ROOT / "data/splits.json")
    if (
        manifest.get("status") != "completed"
        or manifest.get("run_hash") != digest(rows)
        or manifest.get("question_ids") != splits[split]
        or [row["question_id"] for row in rows] != splits[split]
        or manifest.get("config_hash") != digest(manifest["config"])
        or manifest.get("split_hash") != digest(splits)
        or manifest.get("generation_prompt_hash") != digest(SYSTEM_PROMPT)
    ):
        raise ValueError("Saved baseline provenance does not match the frozen split/prompt")
    baseline = load_config("configs/baseline.yaml")
    for key in baseline:
        if key in {"output", "top_k"}:
            continue
        if manifest["config"].get(key) != baseline[key]:
            raise ValueError(f"Upstream baseline configuration mismatch: {key}")
    if manifest["config"]["top_k"] != (6 if split == "smoke" else 10):
        raise ValueError("Expected historical Smoke Top-6 or formal Dev/Test Top-10")
    examples = {r["id"]: r for r in load_questions(PROJECT_ROOT / baseline["questions"])}
    for row in rows:
        run = Run.from_dict(row)
        if run.config_hash != manifest["config_hash"]:
            raise ValueError("Saved row config does not match its manifest")
        if run.question != examples[run.question_id]["query"]:
            raise ValueError("Saved question differs from frozen dataset")
        if [h.display_id for h in run.hits] != list(range(1, len(run.hits) + 1)):
            raise ValueError("Displayed evidence IDs must be contiguous")
    return rows, manifest, examples


def variant_config(variant: str, source_config: dict):
    critic, repair = VARIANTS[variant]
    return team_config(
        {
            "system": "c-postprocessing",
            "version": prompts.VERSION,
            "variant": variant,
            "top_k": source_config["top_k"],
            "enable_critic": critic,
            "enable_repair": repair,
            "critic_prompt_hash": digest(prompts.CRITIC),
            "repair_prompt_hash": digest(prompts.REPAIR),
            "component_model": "qwen3.8-flash",
            "component_temperature": 0,
            "component_max_tokens": 1536,
            "max_revisions": 1,
            "failure_policy": "keep_previous_with_explicit_error",
            "source_generation_config_hash": digest(source_config),
        }
    )


def checkpoint_rows(path: Path, ids: list[str]):
    rows = read_rows(path) if path.exists() else []
    found = {row["question_id"]: row for row in rows}
    if len(found) != len(rows) or not set(found) <= set(ids):
        raise ValueError("Checkpoint has duplicate or unexpected questions")
    return found


async def generate(args, rows, source_manifest, examples, budget):
    source = SavedRuns(rows)
    ids = [row["question_id"] for row in rows]
    provider = QwenJSON(PROJECT_ROOT / "artifacts/c_responses.sqlite3", budget)
    try:
        for variant in args.variants:
            config = variant_config(variant, source_manifest["config"])
            target = (
                PROJECT_ROOT
                / f"outputs/c_postprocessing/{prompts.VERSION}/{variant}/{args.split}.jsonl"
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                m = read_json(target.with_suffix(".manifest.json"))
                if m.get("config_hash") != digest(config) or m.get("run_hash") != digest(
                    read_rows(target)
                ):
                    raise ValueError("Existing output differs; choose a new version")
                continue
            checkpoint = target.with_suffix(".partial.jsonl")
            provenance = checkpoint.with_suffix(".manifest.json")
            identity = {
                "config_hash": digest(config),
                "source_manifest_hash": digest(source_manifest),
                "upstream_run_hash": source_manifest["run_hash"],
                "question_ids": ids,
            }
            if provenance.exists() and read_json(provenance) != identity:
                raise ValueError("Generation checkpoint source/configuration changed")
            write_json(provenance, identity)
            found = checkpoint_rows(checkpoint, ids)
            if any(r["config_hash"] != digest(config) for r in found.values()):
                raise ValueError("Generation checkpoint configuration changed")
            system = PostprocessedSystem(
                source,
                config,
                critic=Critic(provider) if VARIANTS[variant][0] else None,
                repairer=CitationRepairer(provider) if VARIANTS[variant][1] else None,
            )
            semaphore = asyncio.Semaphore(args.concurrency)

            async def one(qid):
                if qid in found:
                    return
                async with semaphore:
                    result = await system.run(qid, examples[qid]["query"])
                    if budget.exhausted:
                        raise BudgetExceeded("Budget cap reached during generation")
                    found[qid] = result.to_dict()
                    with checkpoint.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
                    if len(found) % 10 == 0 or len(found) == len(ids):
                        print(
                            f"generate {args.split}/{variant} {len(found)}/{len(ids)} budget={budget.total:.4f} CNY",
                            flush=True,
                        )

            await asyncio.gather(*(one(qid) for qid in ids))
            completed = SavedRuns([found[qid] for qid in ids])
            await write_system_run(
                completed,
                questions=[{"id": qid, "query": examples[qid]["query"]} for qid in ids],
                question_ids=ids,
                output=target,
                system_id=f"c-review-{variant}-v1",
                config=config,
                split=args.split,
                metadata={
                    "source_manifest_hash": digest(source_manifest),
                    "upstream_run_hash": source_manifest["run_hash"],
                    "generation_prompt_hash": digest(SYSTEM_PROMPT),
                    "generation_prompt_version": source_manifest["generation_prompt_version"],
                    "execution": "saved_evidence_replay",
                    "latency_method": "saved_upstream_plus_measured_c_stages",
                },
            )
            print(f"saved {target.relative_to(PROJECT_ROOT)}", flush=True)
    finally:
        await provider.aclose()


async def score(args, budget):
    config = load_config("configs/evaluation.yaml", evaluation=True)
    examples = {r["id"]: r for r in load_questions(PROJECT_ROOT / "data/raw/MultiHopRAG.json")}
    splits = read_json(PROJECT_ROOT / "data/splits.json")
    for variant in args.variants:
        source_path = (
            PROJECT_ROOT
            / f"outputs/c_postprocessing/{prompts.VERSION}/{variant}/{args.split}.jsonl"
        )
        rows = read_rows(source_path)
        source_manifest = read_json(source_path.with_suffix(".manifest.json"))
        ids = [r["question_id"] for r in rows]
        if (
            ids != splits[args.split]
            or source_manifest.get("status") != "completed"
            or source_manifest.get("run_hash") != digest(rows)
        ):
            raise ValueError("Incomplete or mismatched C generation artifacts")
        target = source_path.with_name(f"{args.split}.evaluation.jsonl")
        if target.exists():
            record = read_json(target.with_suffix(".manifest.json"))
            if (
                record.get("status") != "completed"
                or record.get("run_hash") != digest(rows)
                or record.get("config_hash") != digest(config)
                or record.get("evaluation_hash") != digest(read_rows(target))
            ):
                raise ValueError("Existing evaluation artifacts mismatch")
            continue
        checkpoint = target.with_suffix(".partial.jsonl")
        provenance = checkpoint.with_suffix(".manifest.json")
        identity = {"config_hash": digest(config), "run_hash": digest(rows), "question_ids": ids}
        judge = Judge(config, cache_enabled=True)
        identity["judge_prompt_hash"] = digest(judge.prompt_config())
        for client in (judge.client, judge.support_client):
            hooks = budget.hooks("deepseek")
            for kind in hooks:
                client._client.event_hooks[kind].extend(hooks[kind])
        if provenance.exists() and read_json(provenance) != identity:
            raise ValueError("Scoring checkpoint inputs/protocol changed")
        write_json(provenance, identity)
        found = checkpoint_rows(checkpoint, ids)
        started = time.perf_counter()
        record = {
            **identity,
            "status": "running",
            "config": config,
            "source_manifest_hash": digest(source_manifest),
            "source_provenance": "verified_manifest",
            "cache_enabled": True,
            "split": args.split,
            "system_id": source_manifest["system_id"],
            "created_at": datetime.now(UTC).isoformat(),
            "python": platform.python_version(),
            "versions": {p: version(p) for p in ("ragas", "openai", "httpx", "pydantic")},
        }
        write_json(target.with_suffix(".manifest.json"), record)
        semaphore = asyncio.Semaphore(args.concurrency)

        async def one(row):
            qid = row["question_id"]
            if qid in found:
                return
            async with semaphore:
                if budget.exhausted:
                    raise BudgetExceeded("Budget cap reached")
                result = await evaluate(examples[qid], Run.from_dict(row), judge, config)
                if budget.exhausted:
                    raise BudgetExceeded("Budget cap reached during scoring; retain cache")
                found[qid] = result
                with checkpoint.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                if len(found) % 10 == 0 or len(found) == len(ids):
                    print(
                        f"evaluate {args.split}/{variant} {len(found)}/{len(ids)} budget={budget.total:.4f} CNY",
                        flush=True,
                    )

        try:
            await asyncio.gather(*(one(row) for row in rows))
            ordered = [found[qid] for qid in ids]
            with target.open("x", encoding="utf-8") as handle:
                for row in ordered:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            # JSON object keys become strings: hash the persisted representation,
            # including citation-unit indexes >=10, rather than in-memory int keys.
            ordered = read_rows(target)
            record.update(status="completed", evaluation_hash=digest(ordered))
            write_json(target.with_suffix(".manifest.json"), record)
            write_json(
                target.with_suffix(".summary.json"),
                {
                    **summary(ordered),
                    "manifest": record,
                    "evaluation_hash": digest(ordered),
                    "judge_events": judge.events,
                    "api_events": judge.api_events,
                    "wall_seconds": time.perf_counter() - started,
                },
            )
            print(
                json.dumps(
                    {
                        "variant": variant,
                        "split": args.split,
                        "regression": summary(ordered)["regression"],
                    }
                ),
                flush=True,
            )
        finally:
            await judge.aclose()


async def execute(args):
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    verify_freeze()
    if not args.confirm_api_calls:
        raise ValueError("Explicit --confirm-api-calls required for paid runs")
    if args.split == "test":
        freeze = read_json(PROJECT_ROOT / "configs/c_postprocessing_freeze.json")
        if freeze.get("team_test_coordination") != "all_systems_frozen_confirmed":
            raise ValueError("Confirm the final team freeze before the one-time Test run")
        if freeze.get("status") != "frozen" or freeze.get("prompt_hashes") != {
            "critic": digest(prompts.CRITIC),
            "repair": digest(prompts.REPAIR),
        }:
            raise ValueError("Freeze C's Dev selection before opening Test outputs")
        if not set(args.variants) <= set(freeze["test_variants"]):
            raise ValueError("Test variants were not included in C's Dev freeze")
        for relative, expected in freeze["source_sha256"].items():
            if file_digest(PROJECT_ROOT / relative) != expected:
                raise ValueError(f"Frozen C implementation changed: {relative}")
    budget = Budget(PROJECT_ROOT / "artifacts/c_api_costs.jsonl", args.budget_cny)
    if args.action == "generate":
        rows, manifest, examples = checked_source(Path(args.source), args.split)
        await generate(args, rows, manifest, examples, budget)
    else:
        await score(args, budget)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["generate", "evaluate"])
    parser.add_argument("--source")
    parser.add_argument("--split", choices=["smoke", "dev", "test"], required=True)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=["c1", "c2", "c3"])
    parser.add_argument("--concurrency", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--budget-cny", type=float, default=100.0)
    parser.add_argument("--confirm-api-calls", action="store_true")
    args = parser.parse_args()
    if args.action == "generate" and not args.source:
        parser.error("generate requires --source")
    asyncio.run(execute(args))


if __name__ == "__main__":
    main()

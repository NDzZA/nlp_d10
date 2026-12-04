"""Control and reliability tools; no paid calls without explicit CLI flag."""

from __future__ import annotations

import argparse
import asyncio
import csv
import math
from collections.abc import Sequence
from pathlib import Path

from dotenv import load_dotenv

from nlp_final.config import PROJECT_ROOT, load_config, resolve_path
from nlp_final.evaluation import judged
from nlp_final.io import digest, read_json, read_rows, write_json
from nlp_final.judge import Judge
from nlp_final.models import JsonObject, evidence_scope_marker


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> JsonObject | None:
    if total == 0:
        return None
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return {"lower": center - margin, "upper": center + margin}


def agreement(human: Sequence[str], automatic: Sequence[str]) -> JsonObject:
    applicable = [(h, a) for h, a in zip(human, automatic, strict=True) if h in {"PASS", "FAIL"}]
    valid = [(h, a) for h, a in applicable if a in {"PASS", "FAIL"}]
    true_positive = sum(h == "PASS" and a == "PASS" for h, a in valid)
    true_negative = sum(h == "FAIL" and a == "FAIL" for h, a in valid)
    false_positive = sum(h == "FAIL" and a == "PASS" for h, a in valid)
    false_negative = sum(h == "PASS" and a == "FAIL" for h, a in valid)
    human_pass_n = sum(h == "PASS" for h, _ in applicable)
    human_fail_n = sum(h == "FAIL" for h, _ in applicable)
    observed = (true_positive + true_negative) / len(valid) if valid else None
    if valid:
        valid_human_pass_n = true_positive + false_negative
        valid_human_fail_n = true_negative + false_positive
        auto_pass_n = true_positive + false_positive
        auto_fail_n = true_negative + false_negative
        expected = (valid_human_pass_n * auto_pass_n + valid_human_fail_n * auto_fail_n) / (
            len(valid) * len(valid)
        )
        kappa = (observed - expected) / (1 - expected) if expected != 1 else None
    else:
        kappa = None
    return {
        "applicable_n": len(applicable),
        "valid_n": len(valid),
        "effective_n": len(valid),
        "unresolved_or_na_n": len(applicable) - len(valid),
        "agreement": observed,
        "agreement_wilson_95": wilson_interval(true_positive + true_negative, len(valid)),
        "cohen_kappa": kappa,
        "human_pass_n": human_pass_n,
        "human_fail_n": human_fail_n,
        "false_pass_n": false_positive,
        "false_fail_n": false_negative,
        "true_pass_n": true_positive,
        "true_fail_n": true_negative,
        "agreement_all_applicable": (
            (true_positive + true_negative) / len(applicable) if applicable else None
        ),
    }


def reliability(
    human_path: str | Path, run_a: str | Path, run_b: str | Path, config: JsonObject
) -> JsonObject:
    summaries = [read_json(Path(p).with_suffix(".summary.json")) for p in (run_a, run_b)]
    if any(s.get("cache_enabled") is not False for s in summaries):
        raise ValueError("Both Judge repeats must disable cache")
    if any(s.get("status") != "completed" for s in summaries):
        raise ValueError("Reliability requires complete evaluation runs")
    if any(s["manifest"]["config_hash"] != digest(s["manifest"]["config"]) for s in summaries):
        raise ValueError("Saved evaluation config hash is invalid")
    scoring_config = {key: value for key, value in config.items() if key != "reliability"}
    if any(
        {key: value for key, value in s["manifest"]["config"].items() if key != "reliability"}
        != scoring_config
        for s in summaries
    ):
        raise ValueError("Judge configuration does not match the saved evaluations")
    if summaries[0]["run_hash"] != summaries[1]["run_hash"]:
        raise ValueError("Repeated Judge runs used different answers/evidence")
    if summaries[0]["manifest"]["config_hash"] != summaries[1]["manifest"]["config_hash"]:
        raise ValueError("Repeated Judge configurations differ")
    if summaries[0].get("judge_prompt_hash") != summaries[1].get("judge_prompt_hash"):
        raise ValueError("Judge prompts differ")
    with Path(human_path).open(newline="", encoding="utf-8") as handle:
        human = list(csv.DictReader(handle))
    ids = [r["question_id"] for r in human]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Empty or duplicate human IDs")
    runs = []
    for path, record in zip((run_a, run_b), summaries, strict=True):
        rows = read_rows(path)
        if record.get("evaluation_hash") != digest(rows) or record.get("n") != len(rows):
            raise ValueError("Evaluation file changed or was truncated")
        mapping = {r["question_id"]: r for r in rows}
        if len(mapping) != len(rows) or set(ids) != set(mapping):
            raise ValueError("Human and automatic ID sets must match exactly")
        runs.append(mapping)
    result = {}
    thresholds = config["reliability"]
    for metric in ("answer", "groundedness", "citation_correctness"):
        labels = [r[metric].strip() for r in human]
        if any(label not in {"PASS", "FAIL", "N/A"} for label in labels):
            raise ValueError("Invalid human label")
        first, second = [[r[qid][metric]["status"] for qid in ids] for r in runs]
        stats_a, stats_b = agreement(labels, first), agreement(labels, second)
        applicable_indices = [i for i, h in enumerate(labels) if h != "N/A"]
        repeat = (
            sum(first[i] == second[i] and first[i] in {"PASS", "FAIL"} for i in applicable_indices)
            / len(applicable_indices)
            if applicable_indices
            else 0
        )
        min_n = thresholds["min_answered"] if metric != "answer" else 1
        accepted = (
            all(
                s["valid_n"] >= min_n
                and s["unresolved_or_na_n"] == 0
                and s["agreement"] >= thresholds["human_agreement"]
                for s in (stats_a, stats_b)
            )
            and repeat >= thresholds["repeat_agreement"]
        )
        result[metric] = {
            "run_a": stats_a,
            "run_b": stats_b,
            "repeat_agreement": repeat,
            "repeat_agreement_wilson_95": wilson_interval(
                sum(
                    first[i] == second[i] and first[i] in {"PASS", "FAIL"}
                    for i in applicable_indices
                ),
                len(applicable_indices),
            ),
            "accepted": accepted,
        }
    return {
        "metrics": result,
        "natural_sample_accepted": all(r["accepted"] for r in result.values()),
        "acceptance_policy": {
            "human_agreement": thresholds["human_agreement"],
            "repeat_agreement": thresholds["repeat_agreement"],
            "min_answered": thresholds["min_answered"],
            "requires_no_unresolved_or_na": True,
        },
        "controls_and_selection_manifest_must_be_verified_separately": True,
    }


async def controls(args: argparse.Namespace, config: JsonObject) -> None:
    if not args.confirm_api_calls:
        raise SystemExit("Paid controls require --confirm-api-calls")
    if Path(args.output).exists():
        raise SystemExit("Control result already exists")
    judge = Judge(config, cache_enabled=False)
    try:
        await _run_controls(args, config, judge)
    finally:
        await judge.aclose()


async def _run_controls(args: argparse.Namespace, config: JsonObject, judge: Judge) -> None:
    results = []
    cases = read_json(args.controls)
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Controls require unique IDs and at least one case")
    if any(
        case["metric"] not in {"answer", "support"} or type(case["expected_pass"]) is not bool
        for case in cases
    ):
        raise ValueError("Invalid control metric or expected label")
    for case in cases:
        if case["metric"] == "answer":
            result = await judged(
                judge.accuracy(case["question"], case["response"], case["reference"])
            )
            results.append(
                {
                    "id": case["id"],
                    "mode": "answer",
                    **result,
                    "expected_pass": case["expected_pass"],
                    "matches": (result["status"] == "PASS") == case["expected_pass"]
                    and result["status"] != "UNRESOLVED",
                }
            )
        else:
            contexts = list(case["contexts"])
            scope = case.get("scope")
            if scope is not None:
                if scope not in {"complete", "subset"}:
                    raise ValueError("Control scope must be complete or subset")
                displayed_passages = case.get("displayed_passages", len(contexts))
                contexts = [
                    evidence_scope_marker(
                        included_passages=len(contexts),
                        displayed_passages=displayed_passages,
                        complete_display_set=scope == "complete",
                    ),
                    *contexts,
                ]
            for mode, question in (
                ("original", case["question"]),
                ("neutral", config["citation_question"]),
            ):
                expected = case.get("expected_by_mode", {}).get(mode, case["expected_pass"])
                result = await judged(judge.support(question, case["response"], contexts))
                results.append(
                    {
                        "id": case["id"],
                        "mode": mode,
                        **result,
                        "expected_pass": expected,
                        "matches": (result["status"] == "PASS") == expected
                        and result["status"] != "UNRESOLVED",
                    }
                )
    prompt_config = judge.prompt_config()
    write_json(
        args.output,
        {
            "config_hash": digest(config),
            "judge_prompt_hash": digest(prompt_config),
            "judge_prompt_config": prompt_config,
            "cache_enabled": False,
            "results": results,
            "api_events": judge.api_events,
            "judge_events": judge.events,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="D10 reliability and control tools")
    parser.add_argument("action", choices=("controls", "reliability"))
    parser.add_argument("--config", default="configs/evaluation.yaml")
    parser.add_argument("--controls", default="examples/controls.json")
    parser.add_argument("--human")
    parser.add_argument("--run-a")
    parser.add_argument("--run-b")
    parser.add_argument("--output", required=True)
    parser.add_argument("--confirm-api-calls", action="store_true")
    args = parser.parse_args()
    load_dotenv(PROJECT_ROOT / ".env")
    config = load_config(args.config, evaluation=True)
    for field in ("output", "controls", "human", "run_a", "run_b"):
        value = getattr(args, field)
        if value:
            setattr(args, field, resolve_path(value))
    if args.action == "controls":
        asyncio.run(controls(args, config))
    else:
        if not all((args.human, args.run_a, args.run_b)):
            parser.error("reliability requires --human, --run-a, --run-b")
        if Path(args.output).exists():
            parser.error("Refusing to overwrite output")
        write_json(args.output, reliability(args.human, args.run_a, args.run_b, config))


if __name__ == "__main__":
    main()

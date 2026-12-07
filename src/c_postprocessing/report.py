"""Summarize frozen-split ablations, paired changes and inspectable failure cases."""

from __future__ import annotations

import argparse
from collections import Counter
from statistics import mean

from c_postprocessing.prompts import VERSION
from nlp_final.config import PROJECT_ROOT
from nlp_final.evaluation import summary
from nlp_final.io import digest, read_json, read_rows, write_json


def build(split: str):
    root = PROJECT_ROOT / "outputs/c_postprocessing" / VERSION
    summaries = {}
    evaluations = {}
    generations = {}
    rows = []
    for variant in ("c0", "c1", "c2", "c3"):
        source = root / variant / f"{split}.jsonl"
        evaluation = root / variant / f"{split}.evaluation.jsonl"
        if not evaluation.exists():
            continue
        generations[variant] = read_rows(source)
        evaluations[variant] = read_rows(evaluation)
        em = read_json(evaluation.with_suffix(".manifest.json"))
        if em.get("evaluation_hash") != digest(evaluations[variant]):
            raise ValueError("Evaluation output digest mismatch")
        if em.get("run_hash") != digest(generations[variant]):
            raise ValueError("Evaluation source digest mismatch")
        sums = summary(evaluations[variant])
        stages = [
            s
            for row in generations[variant]
            for s in row["trace"]["c_postprocessing"]["stages"].values()
        ]
        sums["components"] = {
            "changed_answers": sum(
                r["trace"]["c_postprocessing"]["changed"] for r in generations[variant]
            ),
            "stage_errors": sum(s["action"] == "ERROR_KEEP_PREVIOUS" for s in stages),
            "actions": dict(Counter(s["action"] for s in stages)),
            "mean_c_latency_ms": mean(
                r["trace"]["c_postprocessing"]["c_latency_ms"] for r in generations[variant]
            ),
            "successful_stage_api_calls_in_generation": sum(s.get("api_calls", 0) for s in stages),
            "cached_stages": sum(s.get("cache_hit", False) for s in stages),
        }
        sums["provenance"] = {
            "run_hash": em["run_hash"],
            "evaluation_hash": em["evaluation_hash"],
            "judge_prompt_hash": em["judge_prompt_hash"],
            "config_hash": em["config_hash"],
        }
        summaries[variant] = sums
    if "c0" not in summaries:
        raise ValueError("Evaluate C0 before making baseline comparisons")
    base_ids = [r["question_id"] for r in evaluations["c0"]]
    protocol = summaries["c0"]["provenance"]
    cases = []
    for variant, sums in summaries.items():
        if [r["question_id"] for r in evaluations[variant]] != base_ids:
            raise ValueError("Ablations do not contain identical ordered questions")
        if any(sums["provenance"][k] != protocol[k] for k in ("judge_prompt_hash", "config_hash")):
            raise ValueError("Ablations used different judge protocols")
        paired = {"strict_gains": 0, "strict_losses": 0, "answer_gains": 0, "answer_losses": 0}
        for index, (base, candidate) in enumerate(
            zip(evaluations["c0"], evaluations[variant], strict=True)
        ):
            for metric, label in [("regression", "strict"), ("answer", "answer")]:
                b, c = base[metric]["status"], candidate[metric]["status"]
                if c == "PASS" and b != "PASS":
                    paired[label + "_gains"] += 1
                if b == "PASS" and c != "PASS":
                    paired[label + "_losses"] += 1
            if (
                variant != "c0"
                and base["regression"]["status"] != candidate["regression"]["status"]
            ):
                generation = generations[variant][index]
                cases.append(
                    {
                        "variant": variant,
                        "question_id": base["question_id"],
                        "change": f"{base['regression']['status']} -> {candidate['regression']['status']}",
                        "question": generation["question"],
                        "draft": generation["trace"]["c_postprocessing"]["draft"],
                        "final": generation["answer"],
                        "stages": generation["trace"]["c_postprocessing"]["stages"],
                        "metrics_before": base,
                        "metrics_after": candidate,
                        "evidence": generation["hits"],
                    }
                )
        sums["paired_vs_c0"] = paired
        n = sums["n"]

        def pct(x):
            return f"{100 * x / n:.2f}%"

        rows.append(
            f"| {variant} | {sums['answer']['PASS']}/{n} ({pct(sums['answer']['PASS'])}) "
            f"| {sums['regression']['pass']}/{n} ({pct(sums['regression']['pass'])}) "
            f"| {sums['groundedness']['PASS']}/{sums['groundedness']['PASS'] + sums['groundedness']['FAIL']} "
            f"| {sums['citation_pass']['PASS']}/{sums['citation_pass']['PASS'] + sums['citation_pass']['FAIL']} "
            f"| {sums['regression']['unresolved']} | {sums['components']['changed_answers']} "
            f"| {sums['components']['stage_errors']} | {sums['latency_ms']['mean'] / 1000:.2f} |"
        )
    ledger = PROJECT_ROOT / "artifacts/c_api_costs.jsonl"
    costs = read_rows(ledger) if ledger.exists() else []
    cost_total = sum(r["charged_or_reserved_cny"] for r in costs)
    document = f"""# C postprocessing ablations — {split}

Version: `{VERSION}`. C0 = neither module; C1 = critic; C2 = citation repair;
C3 = critic then repair. All use Qwen `qwen3.8-flash` (non-thinking, temperature 0,
max output 1536). Shared judge: `deepseek-flash`, frozen A evaluation config.

| Variant | Answer PASS / all | Strict regression PASS / all | Grounded PASS / resolved applicable | Citation PASS / resolved applicable | Strict unresolved | Changed answers | Stage errors | Mean end-to-end seconds |
|---|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

Groundedness/citation denominators exclude refusals, N/A and unresolved outcomes;
their counts must be read together with Answer and strict regression scores.
Strict unresolved rows remain in the total denominator. Component errors keep
the previous answer and are counted explicitly above. Results are automated
judge outcomes, not independently human-validated correctness labels.

No retrieval/generation was rerun: every variant uses exactly the same saved A0
draft and ordered evidence. C0 is rescored through the identical current judge
and cache used for C1–C3. Reported end-to-end latency = A's saved upstream latency
+ measured C stage latency, with original stage duration reused on cache hits;
this is a replay-based estimate, not a new simultaneous live benchmark.

Conservative cumulative API ledger estimate (all C runs, including previous splits):
**CNY {cost_total:.4f}**. Input cache discounts/free credits are ignored; DeepSeek
uses peak rates, and unsuccessful HTTP attempts retain a cost reservation.
Console bills determine the exact charge. Prior connectivity probes are excluded.
Per-stage API-call counts include validated responses only; the global ledger
also includes calls whose outputs failed validation, plus failed HTTP attempts.

Paired gains/losses, complete counts and hashes: `{split}.ablation.json`.
Inspectable before/after cases (local only): `{split}.cases.json`.
"""
    out = root / "reports"
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        out / f"{split}.ablation.json",
        {"split": split, "variants": summaries, "conservative_cost_cny": cost_total},
    )
    write_json(out / f"{split}.cases.json", cases)
    (out / f"{split}.md").write_text(document, encoding="utf-8")
    print(document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["smoke", "dev", "test"], required=True)
    build(parser.parse_args().split)


if __name__ == "__main__":
    main()

"""Preselected human review packets and paired regression reports; no API calls."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import UTC, datetime
from random import Random

from nlp_final.citations import parse_citation_units, strip_citations
from nlp_final.config import resolve_path
from nlp_final.data import load_questions, validate_splits
from nlp_final.io import digest, read_json, read_rows, write_json
from nlp_final.models import JsonObject
from nlp_final.prompts import REFUSAL


def _passage_markdown(hit: JsonObject) -> str:
    passage = hit["passage"]
    metadata = passage.get("metadata", {})
    source = metadata.get("source", "")
    published_at = metadata.get("published_at", "")
    return "\n\n".join(
        (
            f"#### Passage [{hit['display_id']}] — {passage.get('title', '')}",
            f"Source: {source}; Published: {published_at}",
            passage["text"],
        )
    )


def render_review_form(packet: JsonObject) -> str:
    """Render one combined human-review form from a saved parent packet."""
    samples = packet.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Review packet requires nonempty samples")
    question_ids = [sample.get("question_id") for sample in samples]
    if any(not question_id for question_id in question_ids) or len(question_ids) != len(
        set(question_ids)
    ):
        raise ValueError("Review packet requires unique nonempty question IDs")

    lines = [
        "# Independent human review",
        "",
        "> Complete this form before viewing any automatic Judge score or reason.",
        "> Preserve the first label; record uncertainty in Notes instead of consulting automatic results.",
        "",
        "Allowed labels: `PASS`, `FAIL`, `N/A`.",
        "",
        "- Answer: compare the complete semantic answer with the reference. Do not use evidence support or citation format for this label.",
        "- Groundedness: judge every asserted factual claim, including the direct answer and explanation, against the complete displayed evidence. The explanation is not evidence for the answer; do not use the reference answer as evidence.",
        "- Citation Correctness: for each cited statement, use only that statement's cited evidence subset. PASS requires every cited statement to be fully supported. A response without a cited statement is N/A.",
        "- Exact refusals have Groundedness and Citation Correctness N/A. Answer is PASS only when the question is genuinely unanswerable.",
        "",
        "## Label sheet",
        "",
        "| # | Question ID | Answer | Groundedness | Citation Correctness | Reviewer | Notes |",
        "|---:|---|---|---|---|---|---|",
    ]
    for index, sample in enumerate(samples, 1):
        lines.append(f"| {index} | `{sample['question_id']}` |  |  |  |  |  |")

    for index, sample in enumerate(samples, 1):
        response = sample["response"].strip()
        evidence = sample["displayed_evidence"]
        hit_by_id = {hit["display_id"]: hit for hit in evidence}
        units = parse_citation_units(response, version="v2")
        cited_units = [unit for unit in units if unit.citation_ids]
        lines.extend(
            [
                "",
                f"## Sample {index:03d}: `{sample['question_id']}`",
                "",
                "### Question",
                "",
                sample["question"],
                "",
                "### Reference answer",
                "",
                sample["reference"],
                "",
                "### Model response",
                "",
                response,
                "",
                "### Response without citation markers",
                "",
                strip_citations(response, version="v2"),
                "",
                "### Complete displayed evidence set",
                "",
                "\n\n".join(_passage_markdown(hit) for hit in evidence),
                "",
                "### Statement-to-citation mapping",
                "",
            ]
        )
        if not cited_units:
            lines.append("No cited statement. Citation Correctness must be `N/A`.")
        for unit_index, unit in enumerate(cited_units, 1):
            lines.extend(
                [
                    f"#### Cited statement {unit_index}",
                    "",
                    unit.statement,
                    "",
                    f"Cited passage IDs: {', '.join(str(value) for value in unit.citation_ids)}",
                    "",
                    "Cited evidence subset:",
                    "",
                ]
            )
            valid_hits = [hit_by_id[value] for value in unit.citation_ids if value in hit_by_id]
            invalid_ids = [value for value in unit.citation_ids if value not in hit_by_id]
            if valid_hits:
                lines.append("\n\n".join(_passage_markdown(hit) for hit in valid_hits))
            if invalid_ids:
                lines.append(
                    "Invalid displayed passage IDs: "
                    + ", ".join(str(value) for value in invalid_ids)
                )
        if response == REFUSAL:
            lines.extend(
                [
                    "",
                    "Exact refusal: Groundedness and Citation Correctness must be `N/A`.",
                ]
            )
        lines.extend(
            [
                "",
                "### Human labels",
                "",
                "- Answer: [ ] PASS  [ ] FAIL  [ ] N/A",
                "- Groundedness: [ ] PASS  [ ] FAIL  [ ] N/A",
                "- Citation Correctness: [ ] PASS  [ ] FAIL  [ ] N/A",
                "- Reviewer:",
                "- Notes:",
            ]
        )
    return "\n".join(lines) + "\n"


def historical_selection_ids(records: list[JsonObject]) -> set[str]:
    """Return the transitive historical ID closure retained by selection manifests."""
    excluded = set()
    for record in records:
        excluded.update(record.get("question_ids", []))
        excluded.update(record.get("additional_excluded_question_ids", []))
    return excluded


def select_review(
    rows: list[JsonObject],
    partition: JsonObject,
    *,
    size: int,
    seed: int,
    purpose: str,
    exclude_ids: set[str] | None = None,
    quotas: dict[str, int] | None = None,
) -> JsonObject:
    validate_splits(partition, rows)
    extra_excluded = set(exclude_ids or ())
    known_ids = {row["id"] for row in rows}
    if extra_excluded - known_ids:
        raise ValueError("Excluded review IDs are not present in the dataset")
    if extra_excluded and purpose != "acceptance":
        raise ValueError("Prior review exclusions are only valid for acceptance selection")
    if purpose == "acceptance":
        excluded = set(partition["smoke"] + partition["dev"] + partition["test"])
        excluded.update(extra_excluded)
        eligible_rows = [row for row in rows if row["id"] not in excluded]
    elif purpose in {"dev", "test"}:
        selected_ids = set(partition[purpose])
        eligible_rows = [row for row in rows if row["id"] in selected_ids]
    else:
        raise ValueError("Review purpose must be acceptance, dev or test")
    eligible = [row["id"] for row in eligible_rows]
    if not 0 < size <= len(eligible):
        raise ValueError("Review size outside eligible population")

    buckets: dict[str, list[str]] = defaultdict(list)
    for row in eligible_rows:
        buckets[row["question_type"]].append(row["id"])
    if quotas is None:
        fractional = {key: size * len(bucket) / len(eligible) for key, bucket in buckets.items()}
        counts = {key: int(value) for key, value in fractional.items()}
        for key in sorted(
            fractional, key=lambda value: (-(fractional[value] - counts[value]), value)
        )[: size - sum(counts.values())]:
            counts[key] += 1
    else:
        counts = dict(quotas)
        if (
            set(counts) != set(buckets)
            or any(type(value) is not int or value < 0 for value in counts.values())
            or sum(counts.values()) != size
        ):
            raise ValueError("Stratified quotas must cover every question type and sum to size")
    if any(counts[key] > len(buckets[key]) for key in counts):
        raise ValueError("Stratified quota exceeds eligible population")

    rng = Random(seed)
    selected = []
    for key in sorted(buckets):
        rng.shuffle(buckets[key])
        selected.extend(buckets[key][: counts[key]])
    rng.shuffle(selected)
    return {
        "version": "review-selection-v3-stratified",
        "created_at": datetime.now(UTC).isoformat(),
        "purpose": purpose,
        "seed": seed,
        "dataset_hash": digest(rows),
        "partition_hash": digest(partition),
        "additional_excluded_question_ids": sorted(extra_excluded),
        "population_hash": digest(eligible),
        "stratum_population": {key: len(buckets[key]) for key in sorted(buckets)},
        "stratum_sample": {key: counts[key] for key in sorted(counts)},
        "question_ids": selected,
    }


def review_packet(
    rows: list[JsonObject], runs: list[JsonObject], selection: JsonObject
) -> JsonObject:
    if selection["dataset_hash"] != digest(rows):
        raise ValueError("Review selection dataset mismatch")
    examples = {row["id"]: row for row in rows}
    saved = {row["question_id"]: row for row in runs}
    if len(saved) != len(runs) or set(selection["question_ids"]) - saved.keys():
        raise ValueError("Missing or duplicate saved answers")
    packets = []
    for question_id in selection["question_ids"]:
        example, run = examples[question_id], saved[question_id]
        packets.append(
            {
                "question_id": question_id,
                "question": example["query"],
                "reference": example["answer"],
                "answerable": example["answerable"],
                "response": run["answer"],
                "displayed_evidence": run["hits"],
                "labels": {"answer": "", "groundedness": "", "citation_correctness": ""},
                "reviewer": "",
                "notes": "",
            }
        )
    return {
        "selection_hash": digest(selection),
        "run_hash": digest(runs),
        "instructions": "Label before viewing automatic scores/reasons. Preserve original labels. Copy labels to the documented CSV when finished.",
        "samples": packets,
    }


def compare_regression(baseline: list[JsonObject], candidate: list[JsonObject]) -> JsonObject:
    left = {row["question_id"]: row for row in baseline}
    right = {row["question_id"]: row for row in candidate}
    if (
        not left
        or len(left) != len(baseline)
        or len(right) != len(candidate)
        or left.keys() != right.keys()
    ):
        raise ValueError("Regression comparison requires identical unique question IDs")
    changed = []
    for question_id in left:
        before, after = (
            left[question_id]["regression"]["status"],
            right[question_id]["regression"]["status"],
        )
        if before != after:
            changed.append({"question_id": question_id, "before": before, "after": after})
    return {
        "n": len(left),
        "baseline_hash": digest(baseline),
        "candidate_hash": digest(candidate),
        "new_failures": [
            row for row in changed if row["before"] == "PASS" and row["after"] == "FAIL"
        ],
        "new_unresolved": [row for row in changed if row["after"] == "UNRESOLVED"],
        "fixed": [row for row in changed if row["before"] == "FAIL" and row["after"] == "PASS"],
        "all_changes": changed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preselect blind reviews or compare saved regression results"
    )
    parser.add_argument("action", choices=("select", "packet", "compare"))
    parser.add_argument("--questions", default="data/raw/MultiHopRAG.json")
    parser.add_argument("--splits", default="data/splits.json")
    parser.add_argument("--purpose", choices=("acceptance", "dev", "test"), default="acceptance")
    parser.add_argument("--size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument(
        "--exclude-selection",
        action="append",
        default=[],
        help="Prior acceptance selection to exclude; may be repeated",
    )
    parser.add_argument(
        "--exclude-runs",
        action="append",
        default=[],
        help="Historical run JSONL whose question IDs must be excluded; may be repeated",
    )
    parser.add_argument(
        "--quota",
        action="append",
        default=[],
        metavar="QUESTION_TYPE=COUNT",
        help="Explicit stratified quota; repeat once per question type",
    )
    parser.add_argument("--selection")
    parser.add_argument("--runs")
    parser.add_argument("--baseline")
    parser.add_argument("--candidate")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    target = resolve_path(args.output)
    if target.exists():
        parser.error("Refusing to overwrite review evidence")
    if args.action == "select":
        rows = load_questions(resolve_path(args.questions))
        partition = read_json(resolve_path(args.splits))
        prior_selections = [read_json(resolve_path(path)) for path in args.exclude_selection]
        for record in prior_selections:
            if (
                record.get("purpose") != "acceptance"
                or record.get("dataset_hash") != digest(rows)
                or record.get("partition_hash") != digest(partition)
            ):
                parser.error("Excluded selection does not match this acceptance population")
        exclude_ids = historical_selection_ids(prior_selections)
        prior_runs = [read_rows(resolve_path(path)) for path in args.exclude_runs]
        for run_rows in prior_runs:
            run_ids = [row.get("question_id") for row in run_rows]
            if not run_ids or any(not question_id for question_id in run_ids):
                parser.error("Excluded runs require nonempty question_id fields")
            if len(run_ids) != len(set(run_ids)):
                parser.error("Excluded run contains duplicate question IDs")
            exclude_ids.update(run_ids)
        quotas = None
        if args.quota:
            quotas = {}
            for value in args.quota:
                try:
                    question_type, raw_count = value.split("=", 1)
                    count = int(raw_count)
                except (ValueError, TypeError):
                    parser.error("Each --quota must use QUESTION_TYPE=COUNT")
                if question_type in quotas:
                    parser.error(f"Duplicate quota for {question_type}")
                quotas[question_type] = count
        result = select_review(
            rows,
            partition,
            size=args.size,
            seed=args.seed,
            purpose=args.purpose,
            exclude_ids=exclude_ids,
            quotas=quotas,
        )
        result["excluded_selection_hashes"] = [digest(record) for record in prior_selections]
        result["excluded_run_hashes"] = [digest(run_rows) for run_rows in prior_runs]
    elif args.action == "packet":
        if not args.selection or not args.runs:
            parser.error("packet requires --selection and --runs")
        result = review_packet(
            load_questions(resolve_path(args.questions)),
            read_rows(resolve_path(args.runs)),
            read_json(resolve_path(args.selection)),
        )
    else:
        if not args.baseline or not args.candidate:
            parser.error("compare requires --baseline and --candidate")
        # Matching metric/Judge configuration is required, generator configurations may differ.
        summaries = [
            read_json(resolve_path(path).with_suffix(".summary.json"))
            for path in (args.baseline, args.candidate)
        ]
        comparison_rows = [
            read_rows(resolve_path(path)) for path in (args.baseline, args.candidate)
        ]
        if any(
            record.get("status") != "completed" or record.get("evaluation_hash") != digest(rows)
            for record, rows in zip(summaries, comparison_rows, strict=True)
        ):
            parser.error("Regression comparison requires complete unmodified evaluations")
        if (
            summaries[0]["manifest"]["config_hash"] != summaries[1]["manifest"]["config_hash"]
            or summaries[0]["judge_prompt_hash"] != summaries[1]["judge_prompt_hash"]
        ):
            parser.error("Cannot compare different evaluators")
        result = compare_regression(*comparison_rows)
    write_json(target, result)
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()

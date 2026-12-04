from __future__ import annotations

import math
import re
from collections.abc import Awaitable, Iterable
from statistics import mean

from nlp_final.citations import has_malformed_citations, parse_citation_units, strip_citations
from nlp_final.interfaces import JudgeBackend
from nlp_final.models import Hit, JsonObject, Run, serialize_evidence, serialize_scoped_evidence
from nlp_final.prompts import REFUSAL


def outcome(status: str, score: float | None = None, **details) -> JsonObject:
    if status not in {"PASS", "FAIL", "UNRESOLVED", "N/A"}:
        raise ValueError(f"Unknown metric status: {status}")
    if score is not None and (not math.isfinite(score) or not 0 <= score <= 1):
        raise ValueError("Metric score must be finite and in [0, 1]")
    return {"status": status, "score": score, "details": details}


def propagate(items: Iterable[JsonObject]) -> JsonObject:
    states = [item["status"] for item in items]
    if "FAIL" in states:
        return outcome("FAIL")
    if "UNRESOLVED" in states:
        return outcome("UNRESOLVED")
    return outcome("PASS" if "PASS" in states else "N/A")


async def judged(call: Awaitable[JsonObject]) -> JsonObject:
    try:
        trace = await call
        if not math.isfinite(trace["score"]) or not 0 <= trace["score"] <= 1:
            raise ValueError("Judge returned an invalid score")
        return outcome("PASS" if trace["score"] == 1.0 else "FAIL", trace["score"], trace=trace)
    except Exception as exc:
        return outcome(
            "UNRESOLVED",
            error_type=type(exc).__name__,
            reason=str(exc),
            diagnostics=getattr(exc, "diagnostics", {}),
        )


def evidence_recall(example: JsonObject, hits: list[Hit]) -> JsonObject:
    gold = {
        e.get("title", "").strip().casefold()
        for e in example.get("evidence_list", [])
        if isinstance(e, dict) and e.get("title")
    }
    if not gold:
        return outcome("N/A")
    retrieved = {h.passage.title.strip().casefold() for h in hits}
    return outcome(
        "PASS" if gold <= retrieved else "FAIL",
        len(gold & retrieved) / len(gold),
        gold_n=len(gold),
        matched_n=len(gold & retrieved),
    )


async def evaluate(
    example: JsonObject, run: Run, judge: JudgeBackend, config: JsonObject
) -> JsonObject:
    refusal = run.answer.strip() == REFUSAL
    na = outcome("N/A")
    result = {
        "question_id": run.question_id,
        "pure_refusal": refusal,
        "latency_ms": run.latency_ms,
        "evidence_recall": evidence_recall(example, run.hits),
    }
    if not run.answer.strip() or run.trace.get("system_error"):
        result.update(
            answer=outcome("FAIL", 0, reason="system generation failure"),
            groundedness=na,
            citation_validity=na,
            citation_correctness=na,
            citation_completeness=na,
            citation_pass=na,
            regression=outcome("FAIL"),
        )
        return result
    if refusal:
        answer = outcome(
            "FAIL" if example["answerable"] else "PASS",
            float(not example["answerable"]),
            deterministic_refusal=True,
        )
        result.update(
            answer=answer,
            groundedness=na,
            citation_validity=na,
            citation_correctness=na,
            citation_completeness=na,
            citation_pass=na,
            regression=propagate([answer]),
        )
        return result
    citation_parser_version = config.get("citation_parser_version", "v1")
    response = strip_citations(run.answer, version=citation_parser_version)
    answer = (
        await judged(judge.accuracy(example["query"], response, example["answer"]))
        if example["answerable"]
        else outcome("FAIL", 0, reason="answer to unanswerable question")
    )
    if config.get("answer_mode") == "structured" and example["answerable"]:
        result["answer_accuracy_diagnostic"] = await judged(
            judge.native_accuracy(example["query"], response, example["answer"])
        )
    if run.hits:
        grounded_question = (
            config["citation_question"]
            if config.get("groundedness_question_mode") == "neutral"
            else example["query"]
        )
        grounded_contexts = (
            serialize_scoped_evidence(
                run.hits,
                displayed_passages=len(run.hits),
                complete_display_set=True,
            )
            if config.get("evidence_scope_markers")
            else serialize_evidence(run.hits)
        )
        grounded_call = getattr(judge, "groundedness", None)
        grounded = await judged(
            grounded_call(grounded_question, response, run.hits)
            if grounded_call
            else judge.support(grounded_question, response, grounded_contexts)
        )
    else:
        grounded = outcome("FAIL", 0, reason="No displayed evidence supports a factual answer")
    parsed_units = parse_citation_units(run.answer, version=citation_parser_version)
    parts = [(unit.statement, unit.citation_ids) for unit in parsed_units]
    result["citation_units"] = [unit.to_dict() for unit in parsed_units]
    passages = {h.display_id: h.passage.visible_text() for h in run.hits}
    hits = {h.display_id: h for h in run.hits}
    citations = [int(value) for value in re.findall(r"\[(\d+)\]", run.answer)]
    malformed = has_malformed_citations(run.answer)
    invalid = [i for i in citations if i not in passages]
    validity = (
        outcome(
            "FAIL" if invalid or malformed else "PASS",
            (len(citations) - len(invalid)) / len(citations),
            invalid_ids=invalid,
            malformed=malformed,
        )
        if citations
        else outcome("FAIL" if malformed else "N/A")
    )
    support = {}
    for i, (statement, ids) in enumerate(parts):
        if ids and all(identifier in passages for identifier in ids):
            citation_call = getattr(judge, "citation_support", None)
            citation_question = (
                example["query"]
                if config.get("citation_question_mode") == "original"
                else config["citation_question"]
            )
            cited_hits = [hits[identifier] for identifier in ids]
            complete_display_set = set(ids) == set(passages)
            if citation_call:
                call = (
                    citation_call(
                        citation_question,
                        statement,
                        cited_hits,
                        displayed_passages=len(run.hits),
                        complete_display_set=complete_display_set,
                    )
                    if config.get("evidence_scope_markers")
                    else citation_call(citation_question, statement, cited_hits)
                )
            else:
                contexts = (
                    serialize_scoped_evidence(
                        cited_hits,
                        displayed_passages=len(run.hits),
                        complete_display_set=complete_display_set,
                    )
                    if config.get("evidence_scope_markers")
                    else [passages[identifier] for identifier in ids]
                )
                call = judge.support(citation_question, statement, contexts)
            support[i] = await judged(call)
    scored = [v["score"] for v in support.values() if v["score"] is not None]
    correct = propagate(support.values())
    unresolved_support = sum(v["status"] == "UNRESOLVED" for v in support.values())
    correct.update(
        score=mean(scored) if scored and not unresolved_support else None,
        observed_mean=mean(scored) if scored else None,
        effective_n=len(scored),
        unresolved_n=sum(v["status"] == "UNRESOLVED" for v in support.values()),
        support=support,
    )
    complete_parts = [support.get(i, outcome("FAIL", 0)) for i in range(len(parts))]
    completeness = propagate(complete_parts) if parts else outcome("FAIL", 0)
    unresolved = sum(v["status"] == "UNRESOLVED" for v in complete_parts)
    completeness.update(
        score=None
        if unresolved
        else sum(v["status"] == "PASS" for v in complete_parts) / len(parts)
        if parts
        else 0,
        total_n=len(parts),
        unresolved_n=unresolved,
    )
    citation_pass = propagate([validity, correct, completeness])
    result.update(
        answer=answer,
        groundedness=grounded,
        citation_validity=validity,
        citation_correctness=correct,
        citation_completeness=completeness,
        citation_pass=citation_pass,
        regression=propagate([answer, grounded, citation_pass]),
    )
    return result


def summary(rows: list[JsonObject]) -> JsonObject:
    n = len(rows)
    passed = sum(r["regression"]["status"] == "PASS" for r in rows)
    unresolved = sum(r["regression"]["status"] == "UNRESOLVED" for r in rows)
    result = {
        "n": n,
        "regression": {
            "pass": passed,
            "unresolved": unresolved,
            "fail": n - passed - unresolved,
            "lower": passed / n if n else None,
            "upper": (passed + unresolved) / n if n else None,
        },
    }
    for metric in (
        "answer",
        "answer_accuracy_diagnostic",
        "groundedness",
        "citation_validity",
        "citation_correctness",
        "citation_completeness",
        "citation_pass",
        "evidence_recall",
    ):
        values = [r.get(metric, outcome("N/A")) for r in rows]
        scores = [v["score"] for v in values if v["score"] is not None]
        result[metric] = {
            "mean": mean(scores) if scores else None,
            "score_n": len(scores),
            **{
                state: sum(v["status"] == state for v in values)
                for state in ("PASS", "FAIL", "UNRESOLVED", "N/A")
            },
        }
    latency = sorted(r["latency_ms"] for r in rows)
    result["latency_ms"] = (
        {
            "mean": mean(latency),
            "p50": latency[round((n - 1) * 0.5)],
            "p95": latency[round((n - 1) * 0.95)],
        }
        if n
        else {}
    )
    return result

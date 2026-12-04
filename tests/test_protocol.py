import asyncio
from types import SimpleNamespace

import pytest

from nlp_final.citations import parse_citation_units
from nlp_final.data import create_splits, extend_test_split, validate_splits
from nlp_final.evaluation import evaluate, outcome, propagate, summary
from nlp_final.judge import JudgeProtocolError, validate_trace
from nlp_final.models import Hit, Passage, Run
from nlp_final.pipeline import Pipeline
from nlp_final.prompts import REFUSAL


class FakeJudge:
    def __init__(self, broken=False):
        self.calls = []
        self.broken = broken

    async def accuracy(self, question, response, reference):
        self.calls.append(("answer", question, response, reference))
        return {"score": 1.0}

    async def support(self, question, response, contexts):
        self.calls.append(("support", question, response, contexts))
        if self.broken:
            raise TimeoutError("fake timeout")
        return {"score": float(any(response.rstrip(".") in c for c in contexts))}


def fixture(answer):
    q = {
        "query": "Who acquired Northstar?",
        "answer": "Aster",
        "answerable": True,
        "evidence_list": [{"title": "News"}],
    }
    run = Run(
        "q",
        q["query"],
        answer,
        [Hit(1, Passage("p", "Aster acquired Northstar.", "News"), 1)],
        1,
        "hash",
    )
    return q, run


def test_required_failure_overrides_judge_error():
    assert propagate([outcome("FAIL"), outcome("UNRESOLVED")])["status"] == "FAIL"
    assert propagate([outcome("PASS"), outcome("UNRESOLVED")])["status"] == "UNRESOLVED"


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("Aster acquired Northstar [1].", "PASS"),
        ("Aster acquired Northstar.", "FAIL"),
        ("Aster acquired Northstar [9].", "FAIL"),
        ("Beacon acquired Northstar [1].", "FAIL"),
    ],
)
def test_citation_gates(answer, expected):
    q, run = fixture(answer)
    result = asyncio.run(evaluate(q, run, FakeJudge(), {"citation_question": "Neutral"}))
    assert result["citation_pass"]["status"] == expected


@pytest.mark.parametrize("answerable,expected", [(True, "FAIL"), (False, "PASS")])
def test_refusal_skips_all_judges(answerable, expected):
    q, run = fixture(REFUSAL)
    q["answerable"] = answerable
    judge = FakeJudge()
    result = asyncio.run(evaluate(q, run, judge, {}))
    assert result["regression"]["status"] == expected
    assert result["groundedness"]["status"] == "N/A"
    assert not judge.calls


def test_prefixed_refusal_is_not_the_exact_refusal_contract():
    q, run = fixture(f"No, {REFUSAL[0].lower() + REFUSAL[1:]}")
    judge = FakeJudge()
    result = asyncio.run(evaluate(q, run, judge, {"citation_question": "Neutral"}))
    assert result["pure_refusal"] is False
    assert judge.calls  # it follows the normal answer/evidence path


def test_information_boundaries_and_shared_citation_support():
    q, run = fixture("Aster acquired Northstar [1].")
    judge = FakeJudge()
    result = asyncio.run(evaluate(q, run, judge, {"citation_question": "Neutral"}))
    assert result["regression"]["status"] == "PASS"
    assert len(judge.calls) == 3
    assert judge.calls[0] == ("answer", q["query"], "Aster acquired Northstar.", "Aster")
    assert judge.calls[2][1] == "Neutral"
    assert q["answer"] not in judge.calls[2][3]


def test_groundedness_neutral_question_and_scope_are_routed_without_prompt_change():
    q, run = fixture("Aster acquired Northstar [1].")
    judge = FakeJudge()
    result = asyncio.run(
        evaluate(
            q,
            run,
            judge,
            {
                "citation_question": "Neutral extraction question",
                "groundedness_question_mode": "neutral",
                "evidence_scope_markers": True,
            },
        )
    )
    assert result["groundedness"]["status"] == "PASS"
    grounded_call = judge.calls[1]
    assert grounded_call[1] == "Neutral extraction question"
    assert "COMPLETE_DISPLAY_SET" in grounded_call[3][0]
    assert q["query"] not in "\n".join(grounded_call[3])


def test_original_question_mode_routes_question_to_citation_extraction():
    q, run = fixture("No, Beacon acquired Northstar [1].")
    judge = FakeJudge()
    asyncio.run(
        evaluate(
            q,
            run,
            judge,
            {"citation_question": "Neutral", "citation_question_mode": "original"},
        )
    )
    citation_call = judge.calls[-1]
    assert citation_call[0] == "support"
    assert citation_call[1] == q["query"]
    assert citation_call[2] == "No, Beacon acquired Northstar."


def test_no_citation_is_na_correctness_and_failed_completeness():
    q, run = fixture("Aster acquired Northstar.")
    result = asyncio.run(evaluate(q, run, FakeJudge(), {"citation_question": "Neutral"}))
    assert result["citation_correctness"]["status"] == "N/A"
    assert result["citation_correctness"]["effective_n"] == 0
    assert result["citation_completeness"]["status"] == "FAIL"


def test_judge_failure_is_unresolved_but_missing_citation_is_known_fail():
    q, run = fixture("Aster acquired Northstar [1].")
    result = asyncio.run(evaluate(q, run, FakeJudge(broken=True), {"citation_question": "Neutral"}))
    assert result["regression"]["status"] == "UNRESOLVED"
    run.answer = "Aster acquired Northstar."
    result = asyncio.run(evaluate(q, run, FakeJudge(broken=True), {"citation_question": "Neutral"}))
    assert result["regression"]["status"] == "FAIL"


@pytest.mark.parametrize(
    "statements,verdicts",
    [([], []), (["A"], []), (["A"], [SimpleNamespace(statement="B", verdict=1)]), (["A", "A"], [])],
)
def test_bad_verdict_alignment_never_passes(statements, verdicts):
    with pytest.raises(JudgeProtocolError):
        validate_trace(statements, verdicts)


def test_fixed_disjoint_proportional_splits():
    rows = [
        {"id": str(i), "question_type": "null_query" if i % 5 == 0 else "inference_query"}
        for i in range(1000)
    ]
    a, b = create_splits(rows), create_splits(rows)
    assert a == b
    all_ids = a["smoke"] + a["dev"] + a["test"]
    assert len(set(all_ids)) == 500
    assert list(map(len, [a["smoke"], a["dev"], a["test"]])) == [20, 180, 300]


def test_test600_extension_preserves_original_and_excludes_review_history():
    kinds = ("comparison_query", "inference_query", "temporal_query", "null_query")
    rows = [{"id": str(i), "question_type": kinds[i % 4]} for i in range(1000)]
    original = create_splits(rows)
    reserved = set(original["smoke"] + original["dev"] + original["test"])
    excluded = {row["id"] for row in rows if row["id"] not in reserved}  # eligible pool
    excluded = set(sorted(excluded)[:80])
    first = extend_test_split(rows, original, excluded_ids=excluded, seed=123)
    second = extend_test_split(rows, original, excluded_ids=excluded, seed=123)
    assert first == second
    assert first["smoke"] == original["smoke"]
    assert first["dev"] == original["dev"]
    assert first["test"][:300] == original["test"]
    assert len(first["test"]) == len(set(first["test"])) == 600
    assert not set(first["test"][300:]) & (reserved | excluded)
    assert first["test_extension"]["final_test_strata"] == dict.fromkeys(sorted(kinds), 150)
    validate_splits(first, rows)


def test_test600_extension_rejects_historical_overlap_and_manifest_tampering():
    rows = [{"id": str(i), "question_type": "inference_query"} for i in range(900)]
    original = create_splits(rows)
    with pytest.raises(ValueError, match="Historical exclusions"):
        extend_test_split(rows, original, excluded_ids={original["test"][0]}, seed=123)
    extended = extend_test_split(rows, original, excluded_ids=set(), seed=123)
    extended["test"][0], extended["test"][300] = extended["test"][300], extended["test"][0]
    with pytest.raises(ValueError, match="provenance"):
        validate_splits(extended, rows)


def test_joint_citation_mapping():
    assert [
        (unit.statement, unit.citation_ids)
        for unit in parse_citation_units("A bought B [1][2]. C is older [3].")
    ] == [
        ("A bought B.", (1, 2)),
        ("C is older.", (3,)),
    ]


def test_run_roundtrip_and_system_failure():
    q, run = fixture("")
    assert Run.from_dict(run.to_dict()) == run
    judge = FakeJudge()
    result = asyncio.run(evaluate(q, run, judge, {}))
    assert result["regression"]["status"] == "FAIL"
    assert not judge.calls
    assert summary([result])["regression"]["lower"] == 0


def test_pipeline_catches_system_failure():
    class BrokenRetriever:
        def retrieve(self, *args):
            raise RuntimeError("test failure")

    run = asyncio.run(Pipeline(BrokenRetriever(), None, {"top_k": 1}).run("q", "question"))
    assert run.trace["system_error"]["type"] == "RuntimeError"

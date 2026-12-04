import asyncio
import json

import pytest
from test_judge_adapter import config
from test_protocol import FakeJudge, fixture

from nlp_final.answer_judge import AnswerDecision, render_answer_prompt
from nlp_final.evaluation import evaluate
from nlp_final.judge import Judge


def decision(**overrides):
    return dict(
        direct_answer="Aster",
        matches_gold=True,
        contradictory=False,
        verdict="PASS",
        reason="The asserted entity matches the reference.",
        **overrides,
    )


@pytest.mark.parametrize(
    "patch",
    [
        {"verdict": "FAIL"},
        {"contradictory": True},
        {"direct_answer": None},
        {"reason": " "},
        {"matches_gold": "true"},
    ],
)
def test_inconsistent_or_malformed_decision_rejected(patch):
    data = decision()
    data.update(patch)
    with pytest.raises(ValueError):
        AnswerDecision.model_validate(data)


def test_prompt_excludes_unapproved_inputs_and_preserves_full_answer():
    prompt = render_answer_prompt(
        dict(
            question="Who bought B?",
            response="Aster. Evidence is incomplete.",
            reference="Aster",
            contexts=["SECRET CONTEXT"],
            gold_facts="SECRET FACTS",
        )
    )
    payload = json.loads(prompt.split("INPUT DATA:\n")[1])
    assert set(payload) == {"question", "response", "reference"}
    assert payload["response"] == "Aster. Evidence is incomplete."
    assert "SECRET" not in prompt


def test_structured_answer_cache_and_native_diagnostic_are_separate(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-placeholder")
    cfg = {**config(tmp_path), "answer_mode": "structured"}
    judge = Judge(cfg)
    calls = []

    async def structured(prompt, schema):
        calls.append(prompt)
        return AnswerDecision(**decision())

    async def native(**kwargs):
        from types import SimpleNamespace

        return SimpleNamespace(value=0.75)

    monkeypatch.setattr(judge.llm, "agenerate", structured)
    monkeypatch.setattr(judge.answer, "ascore", native)

    async def run():
        result = await judge.accuracy("Who?", "Aster", "Aster")
        assert result["score"] == 1 and result["decision"]["reason"]
        assert (await judge.accuracy("Who?", "Aster", "Aster"))["cached"]
        assert (await judge.native_accuracy("Who?", "Aster", "Aster"))["score"] == 0.75
        assert len(calls) == 1
        assert "structured_answer" in judge.prompt_config()
        judge.db.execute(
            "UPDATE cache SET value = ? WHERE value LIKE '%decision%'",
            (json.dumps({**result, "score": 0}),),
        )
        judge.db.commit()
        with pytest.raises(ValueError):
            await judge.accuracy("Who?", "Aster", "Aster")
        await judge.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("broken", [False, True])
def test_native_diagnostic_cannot_fail_formal_regression(broken):
    class DiagnosticJudge(FakeJudge):
        async def native_accuracy(self, *args):
            if broken:
                raise TimeoutError("Diagnostic unavailable")
            return {"score": 0.75}

    example, run = fixture("Aster acquired Northstar [1].")
    result = asyncio.run(
        evaluate(
            example,
            run,
            DiagnosticJudge(),
            {
                "answer_mode": "structured",
                "citation_question": "Neutral",
            },
        )
    )
    assert result["answer"]["status"] == "PASS"
    assert result["regression"]["status"] == "PASS"
    assert result["answer_accuracy_diagnostic"]["status"] == ("UNRESOLVED" if broken else "FAIL")

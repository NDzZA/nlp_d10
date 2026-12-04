import asyncio
from types import SimpleNamespace

import pytest
import yaml

from nlp_final.config import load_config
from nlp_final.judge import Judge
from nlp_final.models import Hit, Passage
from nlp_final.validation import agreement


def config(tmp_path):
    result = yaml.safe_load(open("configs/evaluation.yaml"))
    result["answer_mode"] = "native"
    result["cache"] = str(tmp_path / "judge.sqlite3")
    return result


def prepare(monkeypatch, tmp_path, enabled=True):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-placeholder")
    judge = Judge(config(tmp_path), cache_enabled=enabled)
    calls = []

    async def score(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(value=1.0)

    monkeypatch.setattr(judge.answer, "ascore", score)
    return judge, calls


def test_actual_native_prompts_serializable(monkeypatch, tmp_path):
    judge, _ = prepare(monkeypatch, tmp_path)
    prompts = judge.prompt_config()
    assert len(prompts) == 4
    assert all(p["instruction"] and p["renderer_source"] for p in prompts.values())


def test_cache_hit_and_input_invalidation(monkeypatch, tmp_path):
    judge, calls = prepare(monkeypatch, tmp_path)
    asyncio.run(judge.accuracy("q", "r", "gold"))
    result = asyncio.run(judge.accuracy("q", "r", "gold"))
    assert result["cached"] and len(calls) == 1
    asyncio.run(judge.accuracy("q", "different", "gold"))
    assert len(calls) == 2
    judge.config = {**judge.config, "judge_model": "changed"}
    asyncio.run(judge.accuracy("q", "r", "gold"))
    assert len(calls) == 3


def test_disabled_cache_calls_every_time(monkeypatch, tmp_path):
    judge, calls = prepare(monkeypatch, tmp_path, enabled=False)
    for _ in range(2):
        asyncio.run(judge.accuracy("q", "r", "gold"))
    assert len(calls) == 2
    assert not tmp_path.joinpath("judge.sqlite3").exists()


def test_agreement_reports_validity_kappa_and_human_counts():
    stats = agreement(["PASS", "FAIL", "PASS", "N/A"], ["FAIL", "PASS", "UNRESOLVED", "PASS"])
    assert stats["valid_n"] == 2 and stats["unresolved_or_na_n"] == 1
    assert stats["cohen_kappa"] == -1.0
    assert stats["human_pass_n"] == 2
    assert stats["human_fail_n"] == 1


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -1, 1.1])
def test_invalid_accuracy_not_cached(monkeypatch, tmp_path, score):
    judge, _ = prepare(monkeypatch, tmp_path)

    async def bad(**kwargs):
        return SimpleNamespace(value=score)

    monkeypatch.setattr(judge.answer, "ascore", bad)
    with pytest.raises(ValueError):
        asyncio.run(judge.accuracy("q", "r", "gold"))


def test_default_evaluation_config_is_current_protocol():
    current = load_config("configs/evaluation.yaml", evaluation=True)
    assert current["protocol_version"] == "d10-ragas-v1.5.3-final"
    assert current["groundedness_question_mode"] == "neutral"
    assert current["citation_question_mode"] == "neutral"
    assert current["evidence_prompt_addendum"] == "minimal-v1"
    assert current["reliability"]["human_agreement"] == 0.90
    assert current["reliability"]["repeat_agreement"] == 0.90
    assert current["reliability"]["min_answered"] == 15


def test_ragas_citation_uses_original_question_only_for_statement_extraction(monkeypatch, tmp_path):
    judge, _ = prepare(monkeypatch, tmp_path, enabled=False)
    observed = {}

    async def extract(question, response):
        observed["extract"] = (question, response)
        return ["No, Aster did not acquire Northstar."]

    async def nli(statements, context):
        observed["nli"] = (statements, context)
        return SimpleNamespace(
            statements=[
                SimpleNamespace(
                    statement=statements[0], verdict=1, reason="The passage directly supports it."
                )
            ]
        )

    monkeypatch.setattr(judge.faithful, "_create_statements", extract)
    monkeypatch.setattr(judge.faithful, "_create_verdicts", nli)
    hit = Hit(
        7,
        Passage(
            "p",
            "Beacon, not Aster, acquired Northstar.",
            "Acquisition report",
            {"source": "Wire", "published_at": "2026-01-02"},
        ),
        1.0,
    )
    result = asyncio.run(
        judge.citation_support(
            "Did Aster acquire Northstar?",
            "No, Aster did not acquire Northstar.",
            [hit],
            displayed_passages=1,
            complete_display_set=True,
        )
    )
    assert result["score"] == 1.0
    assert observed["extract"] == (
        "Did Aster acquire Northstar?",
        "No, Aster did not acquire Northstar.",
    )
    statements, context = observed["nli"]
    assert statements == ["No, Aster did not acquire Northstar."]
    assert "COMPLETE_DISPLAY_SET" in context
    assert hit.passage.visible_text() in context
    assert "Did Aster acquire Northstar?" not in context


def test_scope_markers_reach_nli_without_unreferenced_content(monkeypatch, tmp_path):
    candidate = config(tmp_path)
    candidate["evidence_scope_markers"] = True
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-placeholder")
    judge = Judge(candidate, cache_enabled=False)
    observed = []

    async def extract(question, response):
        return [response]

    async def nli(statements, context):
        observed.append(context)
        return SimpleNamespace(
            statements=[SimpleNamespace(statement=statements[0], verdict=1, reason="supported")]
        )

    monkeypatch.setattr(judge.faithful, "_create_statements", extract)
    monkeypatch.setattr(judge.faithful, "_create_verdicts", nli)
    cited = Hit(1, Passage("p1", "Cited fact.", "Cited"), 1.0)
    asyncio.run(
        judge.citation_support(
            "Neutral",
            "Cited fact.",
            [cited],
            displayed_passages=2,
            complete_display_set=False,
        )
    )
    assert "CITED_SUBSET" in observed[0]
    assert "displayed_passages=2" in observed[0]
    assert "Cited fact." in observed[0]
    assert "Uncited fact" not in observed[0]


def test_judge_allows_only_one_extra_structured_attempt(monkeypatch, tmp_path):
    judge, _ = prepare(monkeypatch, tmp_path, enabled=False)
    assert judge.client.max_retries == 2  # Answer path is unchanged.
    assert judge.support_client.max_retries == 0
    assert judge.faithful.llm.model_args["max_retries"] == 0


def test_support_retries_api_failure_once_but_not_semantic_fail(monkeypatch, tmp_path):
    import httpx
    from openai import APIConnectionError

    judge, _ = prepare(monkeypatch, tmp_path, enabled=False)
    extraction_calls = 0
    nli_calls = 0

    async def extract(question, response):
        nonlocal extraction_calls
        extraction_calls += 1
        if extraction_calls == 1:
            raise APIConnectionError(request=httpx.Request("POST", "https://example.test"))
        return ["Aster acquired Northstar."]

    async def nli(statements, context):
        nonlocal nli_calls
        nli_calls += 1
        return SimpleNamespace(
            statements=[
                SimpleNamespace(
                    statement=statements[0], verdict=0, reason="The passage contradicts it."
                )
            ]
        )

    monkeypatch.setattr(judge.faithful, "_create_statements", extract)
    monkeypatch.setattr(judge.faithful, "_create_verdicts", nli)
    result = asyncio.run(judge.support("Who?", "Aster acquired Northstar.", ["Beacon did."]))
    assert result["score"] == 0.0
    assert result["attempts"] == {"statement_extraction": 2, "nli": 1}
    assert extraction_calls == 2
    assert nli_calls == 1


def test_support_retries_truncated_structured_output_once(monkeypatch, tmp_path):
    from instructor.core import IncompleteOutputException

    judge, _ = prepare(monkeypatch, tmp_path, enabled=False)
    calls = 0

    async def extract(question, response):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise IncompleteOutputException()
        return ["Aster acquired Northstar."]

    async def nli(statements, context):
        return SimpleNamespace(
            statements=[
                SimpleNamespace(statement=statements[0], verdict=1, reason="Direct support.")
            ]
        )

    monkeypatch.setattr(judge.faithful, "_create_statements", extract)
    monkeypatch.setattr(judge.faithful, "_create_verdicts", nli)
    result = asyncio.run(judge.support("Who?", "Aster acquired Northstar.", ["Aster did."]))
    assert result["score"] == 1.0
    assert result["attempts"]["statement_extraction"] == 2
    assert calls == 2


def test_empty_statements_and_alignment_errors_are_not_retried(monkeypatch, tmp_path):
    judge, _ = prepare(monkeypatch, tmp_path, enabled=False)
    extraction_calls = 0
    nli_calls = 0

    async def empty(question, response):
        nonlocal extraction_calls
        extraction_calls += 1
        return []

    monkeypatch.setattr(judge.faithful, "_create_statements", empty)
    with pytest.raises(ValueError, match="Empty"):
        asyncio.run(judge.support("Who?", "Aster.", ["Aster did."]))
    assert extraction_calls == 1

    async def extract(question, response):
        return ["Aster acquired Northstar."]

    async def misaligned(statements, context):
        nonlocal nli_calls
        nli_calls += 1
        return SimpleNamespace(
            statements=[SimpleNamespace(statement="Different claim.", verdict=1, reason="Bad")]
        )

    monkeypatch.setattr(judge.faithful, "_create_statements", extract)
    monkeypatch.setattr(judge.faithful, "_create_verdicts", misaligned)
    with pytest.raises(ValueError, match="match"):
        asyncio.run(judge.support("Who?", "Aster.", ["Aster did."]))
    assert nli_calls == 1

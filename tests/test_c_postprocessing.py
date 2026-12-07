from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest

from c_postprocessing.components import CitationRepairer, Critic, PostprocessedSystem, SavedRuns
from c_postprocessing.freeze import choose_variant
from c_postprocessing.provider import Budget, BudgetExceeded, QwenJSON
from nlp_final.io import digest
from nlp_final.models import Hit, Passage, Run
from nlp_final.prompts import REFUSAL


def saved():
    return Run(
        "q-1",
        "Which event was earlier?",
        "A was earlier. [1][2]",
        [
            Hit(1, Passage("a", "A happened in 2000."), 0.9),
            Hit(2, Passage("b", "B happened in 2005."), 0.8),
        ],
        1500.0,
        "upstream-hash",
        {"stage_latency_ms": {"generation": 1400}},
    )


class FakeJSON:
    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.calls = []

    async def call(self, prompt, inputs):
        self.calls.append((prompt, deepcopy(inputs)))
        value = self.decisions.pop(0)
        if isinstance(value, Exception):
            raise value
        return value, {"latency_ms": 100.0, "api_calls": 1, "cache_hit": False}


def test_disabled_modules_preserve_draft_hits_and_latency():
    original = saved()
    config = {"variant": "c0"}
    wrapper = PostprocessedSystem(SavedRuns([original.to_dict()]), config)
    run = asyncio.run(wrapper.run(original.question_id, original.question))
    assert run.answer == original.answer
    assert run.hits == original.hits
    assert run.latency_ms == original.latency_ms
    assert run.config_hash == digest(config)
    assert run.trace["c_postprocessing"]["stages"] == {}


def test_combined_stages_chain_answers_without_gold_or_mutating_upstream():
    original = saved()
    corrected = "Event A occurred earlier. [1][2]"
    repaired = "Event A occurred earlier. [1][2]"
    provider = FakeJSON(
        [
            {"action": "REVISE", "issues": ["Clarify event identity"], "answer": corrected},
            {"action": "KEEP", "issues": [], "answer": repaired},
        ]
    )
    upstream = SavedRuns([original.to_dict()])
    wrapper = PostprocessedSystem(
        upstream, {"variant": "c3"}, critic=Critic(provider), repairer=CitationRepairer(provider)
    )
    result = asyncio.run(wrapper.run(original.question_id, original.question))
    assert provider.calls[1][1]["draft"] == corrected
    assert result.answer == repaired
    assert result.latency_ms == 1700.0
    assert result.hits == original.hits
    assert upstream.runs["q-1"].to_dict() == original.to_dict()
    for _, inputs in provider.calls:
        assert set(inputs) == {"question", "draft", "displayed_evidence"}
        assert "[1]" in inputs["displayed_evidence"][0]
        assert "A happened in 2000." in inputs["displayed_evidence"][0]


@pytest.mark.parametrize(
    "bad",
    [
        {"action": "KEEP", "issues": [], "answer": "Changed meaning. [1]"},
        {"action": "REPAIR", "issues": [], "answer": "A was earlier. [99]"},
        {"action": "REPAIR", "issues": [], "answer": "A was earlier."},
        {"action": "ABSTAIN", "issues": [], "answer": "I don't know."},
        {"action": "REPAIR", "issues": [], "answer": "A was earlier. [1]", "gold": "leak"},
    ],
)
def test_invalid_repair_rolls_back_with_error_and_keeps_the_question(bad):
    original = saved()
    provider = FakeJSON([bad])
    wrapper = PostprocessedSystem(
        SavedRuns([original.to_dict()]), {"variant": "c2"}, repairer=CitationRepairer(provider)
    )
    result = asyncio.run(wrapper.run(original.question_id, original.question))
    assert result.answer == original.answer
    assert result.hits == original.hits
    assert result.trace["c_postprocessing"]["stages"]["repair"]["action"] == "ERROR_KEEP_PREVIOUS"


def test_refusal_can_be_reconsidered_by_critic_but_repair_alone_skips_it():
    original = saved()
    original.answer = REFUSAL
    provider = FakeJSON([{"action": "REVISE", "issues": [], "answer": "A was earlier. [1][2]"}])
    critic = Critic(provider)
    answer, _ = asyncio.run(critic.revise(original.question, original.answer, original.hits))
    assert answer != REFUSAL
    answer = asyncio.run(
        CitationRepairer(provider).repair(original.question, REFUSAL, original.hits)
    )
    assert answer == REFUSAL
    assert len(provider.calls) == 1


def test_budget_exception_is_not_converted_to_a_completed_answer():
    original = saved()
    provider = FakeJSON([BudgetExceeded("budget")])
    wrapper = PostprocessedSystem(
        SavedRuns([original.to_dict()]), {"variant": "c1"}, critic=Critic(provider)
    )
    with pytest.raises(BudgetExceeded):
        asyncio.run(wrapper.run(original.question_id, original.question))


def test_upstream_identity_cannot_change():
    class WrongUpstream:
        async def run(self, question_id, question):
            return saved()

    with pytest.raises(ValueError, match="identity"):
        asyncio.run(PostprocessedSystem(WrongUpstream(), {"x": 1}).run("q-2", "Different?"))


def test_budget_reserves_before_network_and_settles_actual_usage(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    budget = Budget(ledger, limit=0.1)
    hooks = budget.hooks("qwen")
    request = httpx.Request("POST", "https://example.test/v1", json={"max_tokens": 1536})
    asyncio.run(hooks["request"][0](request))
    reserved = budget.total
    assert reserved > 0
    response = httpx.Response(
        200,
        request=request,
        json={"model": "qwen3.8-flash", "usage": {"prompt_tokens": 1000, "completion_tokens": 100}},
    )
    asyncio.run(hooks["response"][0](response))
    assert budget.total == pytest.approx((1000 * 0.8 + 100 * 2.7) / 1e6)
    assert Budget(ledger, limit=0.1).total == pytest.approx(budget.total)
    assert len([json.loads(x) for x in ledger.read_text().splitlines()]) == 2
    tiny = Budget(tmp_path / "tiny.jsonl", limit=0.00001)
    with pytest.raises(BudgetExceeded):
        asyncio.run(tiny.hooks("deepseek")["request"][0](request))
    assert tiny.exhausted
    assert tiny.total == 0


def test_response_cache_survives_restart_and_does_not_cross_workspaces(tmp_path, monkeypatch):
    calls = []

    class FakeClient:
        def __init__(self, **kwargs):
            self.base_url = kwargs["base_url"]
            self.http = kwargs["http_client"]
            self.chat = SimpleNamespace(completions=self)

        async def create(self, **kwargs):
            calls.append((self.base_url, kwargs))
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(
                            content=json.dumps({"action": "KEEP", "issues": [], "answer": "A. [1]"})
                        ),
                    )
                ],
                model="qwen3.8-flash",
                usage=None,
            )

        async def close(self):
            await self.http.aclose()

    monkeypatch.setattr("c_postprocessing.provider.AsyncOpenAI", FakeClient)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "offline-key-only")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://workspace-a.test/compatible-mode/v1")
    budget = Budget(tmp_path / "ledger.jsonl")
    cache = tmp_path / "cache.sqlite3"

    async def request_once():
        client = QwenJSON(cache, budget)
        try:
            return await client.call("unchanged prompt", {"question": "Q?", "draft": "A. [1]"})
        finally:
            await client.aclose()

    first = asyncio.run(request_once())
    second = asyncio.run(request_once())
    assert first[0] == second[0]
    assert first[1]["api_calls"] == 1
    assert second[1]["api_calls"] == 0
    assert second[1]["cache_hit"]
    assert len(calls) == 1
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://workspace-b.test/compatible-mode/v1")
    third = asyncio.run(request_once())
    assert third[1]["api_calls"] == 1
    assert len(calls) == 2


def test_dev_selection_rejects_answer_accuracy_loss_and_unnecessary_modules():
    def metrics(strict, answer, latency):
        return {
            "answer": {"PASS": answer},
            "regression": {"pass": strict},
            "components": {"mean_c_latency_ms": latency},
        }

    variants = {
        "c0": metrics(40, 104, 0),
        "c1": metrics(42, 103, 2000),
        "c2": metrics(41, 104, 1000),
        "c3": metrics(41, 104, 3000),
    }
    assert choose_variant(variants) == "c2"
    variants["c2"] = metrics(40, 104, 1000)
    variants["c3"] = metrics(40, 104, 3000)
    assert choose_variant(variants) == "c0"
    with pytest.raises(ValueError, match="four"):
        choose_variant({"c0": variants["c0"]})

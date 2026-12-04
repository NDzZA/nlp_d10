from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from nlp_final.citations import has_malformed_citations, parse_citation_units, strip_citations
from nlp_final.config import BaselineConfig, load_config
from nlp_final.data import create_splits, load_chunked_corpus
from nlp_final.generation import DeepSeekGenerator, QwenGenerator
from nlp_final.io import digest, write_json
from nlp_final.judge import JudgeProtocolError, validate_trace
from nlp_final.models import Hit, Passage, Run, serialize_evidence, serialize_scoped_evidence
from nlp_final.prompts import PROMPT_VERSION, SYSTEM_PROMPT
from nlp_final.review import (
    compare_regression,
    historical_selection_ids,
    render_review_form,
    select_review,
)


@pytest.mark.parametrize("text", ["Claim [1", "Claim 1]", "Claim [1, 2]", "Claim [abc]."])
def test_invalid_bracket_formats(text):
    assert has_malformed_citations(text)


def test_citation_offsets_and_abbreviation():
    text = "Dr. Smith acquired Northstar. [1] Aster launched Echo [2]."
    units = parse_citation_units(text)
    assert len(units) == 2
    assert units[0].statement == "Dr. Smith acquired Northstar."
    assert units[0].citation_ids == (1,)
    assert all(text[unit.source_start : unit.source_end] == unit.source_text for unit in units)


def test_citation_split_handles_decimals_abbreviations_and_closing_quotes():
    text = "Dr. Smith reported revenue of 3.14 million [1]. He said “Done.” [2] Next claim [3]."
    units = parse_citation_units(text)
    assert [(unit.statement, unit.citation_ids) for unit in units] == [
        ("Dr. Smith reported revenue of 3.14 million.", (1,)),
        ("He said “Done.”", (2,)),
        ("Next claim.", (3,)),
    ]
    assert all(text[unit.source_start : unit.source_end] == unit.source_text for unit in units)


def test_citation_split_keeps_company_abbreviation_inside_sentence():
    units = parse_citation_units("Aster Inc. acquired Northstar [1]. It launched Echo [2].")
    assert [(unit.statement, unit.citation_ids) for unit in units] == [
        ("Aster Inc. acquired Northstar.", (1,)),
        ("It launched Echo.", (2,)),
    ]


def test_citation_split_keeps_multi_period_initialism_and_handles_lowercase_start():
    units = parse_citation_units(
        'The device is called "EP-133 K.O. II" [1]. next, it supports Android [2].'
    )
    assert [(unit.statement, unit.citation_ids) for unit in units] == [
        ('The device is called "EP-133 K.O. II".', (1,)),
        ("next, it supports Android.", (2,)),
    ]


def test_strip_citations_preserves_lexical_and_newline_boundaries():
    assert strip_citations("Alpha[1]Beta [2].\nGamma[3]") == "Alpha Beta.\nGamma"


def test_legacy_citation_parser_remains_available_for_historical_protocol():
    text = 'The device is called "EP-133 K.O. II" [1]. Next claim [2].'
    assert len(parse_citation_units(text, version="v1")) == 3
    assert len(parse_citation_units(text, version="v2")) == 2
    assert strip_citations("Alpha[1]Beta", version="v1") == "AlphaBeta"


def test_shared_evidence_serialization_preserves_order_metadata_and_content():
    hits = [
        Hit(
            2,
            Passage(
                "p2",
                "Second content, unchanged.",
                "Second title",
                {"source": "Wire", "published_at": "2026-01-02", "private": "hidden"},
            ),
            0.9,
        ),
        Hit(1, Passage("p1", "First content.", "First title", {"source": "Daily"}), 0.8),
    ]
    judged = serialize_evidence(hits)
    generated = serialize_evidence(hits, include_display_ids=True)
    assert judged == [hit.passage.visible_text() for hit in hits]
    assert generated == [f"[{hit.display_id}]\n{visible}" for hit, visible in zip(hits, judged)]
    assert "Second content, unchanged." in judged[0]
    assert '"source": "Wire"' in judged[0]
    assert '"published_at": "2026-01-02"' in judged[0]
    assert "private" not in judged[0]


def test_scoped_evidence_adds_only_protocol_metadata():
    hits = [Hit(1, Passage("p", "Aster acquired Northstar.", "Report"), 1.0)]
    complete = serialize_scoped_evidence(hits, displayed_passages=1, complete_display_set=True)
    subset = serialize_scoped_evidence(hits, displayed_passages=2, complete_display_set=False)
    assert "COMPLETE_DISPLAY_SET" in complete[0]
    assert "CITED_SUBSET" in subset[0]
    assert "included_passages=1" in subset[0] and "displayed_passages=2" in subset[0]
    assert complete[1:] == subset[1:] == serialize_evidence(hits)


@pytest.mark.parametrize("reason", ["length", "content_filter", None])
def test_truncated_or_filtered_generation_rejected(monkeypatch, reason):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-placeholder")
    config = load_config("configs/baseline.yaml")
    config.update(provider="deepseek", model="deepseek-flash")
    generator = DeepSeekGenerator(config)

    async def fake_create(**kwargs):
        assert kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
        return SimpleNamespace(
            choices=[
                SimpleNamespace(finish_reason=reason, message=SimpleNamespace(content="partial"))
            ]
        )

    monkeypatch.setattr(generator.client.chat.completions, "create", fake_create)
    with pytest.raises(ValueError, match="incomplete"):
        asyncio.run(generator.generate("question", []))
    asyncio.run(generator.aclose())


def test_qwen_uses_dashscope_key_endpoint_and_disables_thinking(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "offline-qwen-placeholder")
    monkeypatch.setenv(
        "DASHSCOPE_BASE_URL",
        "https://llm-example.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    )
    config = load_config("configs/baseline.yaml")
    generator = QwenGenerator(config)

    async def fake_create(**kwargs):
        assert kwargs["model"] == "qwen3.8-flash"
        assert kwargs["max_tokens"] == 1536
        assert kwargs["extra_body"] == {"enable_thinking": False}
        return SimpleNamespace(
            model="qwen3.8-flash",
            usage=SimpleNamespace(
                model_dump=lambda: {
                    "prompt_tokens": 12,
                    "completion_tokens": 1,
                    "total_tokens": 13,
                }
            ),
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="OK"))],
        )

    monkeypatch.setattr(generator.client.chat.completions, "create", fake_create)
    answer, usage = asyncio.run(generator.generate("question", []))
    assert answer == "OK"
    assert usage["provider"] == "dashscope"
    assert usage["total_tokens"] == 13
    assert "offline-qwen-placeholder" not in repr(usage)
    asyncio.run(generator.aclose())


def test_qwen_requires_explicit_region_workspace_base_url(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "offline-qwen-placeholder")
    monkeypatch.delenv("DASHSCOPE_BASE_URL", raising=False)
    with pytest.raises(ValueError, match="DASHSCOPE_BASE_URL"):
        QwenGenerator(load_config("configs/baseline.yaml"))


def test_duplicate_display_ids_cannot_change_evidence_mapping():
    with pytest.raises(ValueError, match="duplicate"):
        Run(
            "q",
            "Question?",
            "Answer",
            [Hit(1, Passage("p", "one"), 1), Hit(1, Passage("p2", "two"), 1)],
            1,
            "hash",
        )


def test_config_rejects_typos_and_invalid_overlap():
    config = load_config("configs/baseline.yaml")
    assert config["provider"] == "dashscope"
    assert config["model"] == "qwen3.8-flash"
    assert config["chunk_tokens"] == 256
    assert config["overlap_tokens"] == 32
    assert config["top_k"] == 10
    with pytest.raises(ValueError):
        BaselineConfig.model_validate({**config, "topk": 20})
    with pytest.raises(ValueError):
        BaselineConfig.model_validate({**config, "overlap_tokens": 256})


def test_all_retained_generation_configs_use_qwen():
    configs = [
        load_config(path)
        for path in (
            "configs/baseline.yaml",
            "configs/smoke/qwen38flash.yaml",
            "configs/dev/topk4.yaml",
            "configs/dev/topk6.yaml",
            "configs/dev/topk10.yaml",
        )
    ]
    assert {config["provider"] for config in configs} == {"dashscope"}
    assert {config["model"] for config in configs} == {"qwen3.8-flash"}
    assert {config["chunk_tokens"] for config in configs} == {256}
    assert {config["max_tokens"] for config in configs} == {1536}


def test_smoke_config_matches_accepted_100_case_generation():
    smoke = load_config("configs/smoke/qwen38flash.yaml")
    assert smoke["top_k"] == 6
    assert digest(smoke) == "f4e88b1ccba86da6ffe36dfc2d12aaf179c11ccaa8011afca800c82d012d8c55"


def test_generator_v3_version_and_manifest_hash_management_are_preserved():
    assert PROMPT_VERSION == "baseline-cited-v3"
    assert (
        digest(SYSTEM_PROMPT) == "bceb420c44bd4d106b313c6d75f46081481b7b9944ea5b62f6261e8aadff6019"
    )


def test_dev_topk_configs_change_only_topk_and_output():
    configs = [load_config(f"configs/dev/topk{k}.yaml") for k in (4, 6, 10)]
    assert [config["top_k"] for config in configs] == [4, 6, 10]
    baseline = configs[1]
    for config in configs:
        differences = {key for key in baseline if config[key] != baseline[key]}
        assert differences <= {"top_k", "output"}
        assert config["chunk_tokens"] == 256
        assert config["overlap_tokens"] == 32
        assert config["index"] == baseline["index"]


def test_combined_review_form_contains_all_metric_inputs_and_one_label_sheet():
    packet = {
        "samples": [
            {
                "question_id": "q1",
                "question": "Who acquired Northstar?",
                "reference": "Aster — reference-only wording",
                "response": "Aster acquired Northstar [1]. It closed in May [2].",
                "displayed_evidence": [
                    {
                        "display_id": 1,
                        "score": 1.0,
                        "passage": {
                            "id": "p1",
                            "title": "Acquisition",
                            "text": "Aster acquired Northstar.",
                            "metadata": {"source": "Wire", "published_at": "2026-01-01"},
                        },
                    },
                    {
                        "display_id": 2,
                        "score": 0.9,
                        "passage": {
                            "id": "p2",
                            "title": "Closing",
                            "text": "The transaction closed in May.",
                            "metadata": {"source": "Daily"},
                        },
                    },
                ],
            }
        ]
    }
    form = render_review_form(packet)

    assert form.count("## Label sheet") == 1
    assert "Who acquired Northstar?" in form
    assert "reference-only wording" in form
    assert "Complete displayed evidence set" in form
    assert "The explanation is not evidence for the answer" in form
    assert "Cited statement 1" in form and "Cited statement 2" in form
    assert "- Answer: [ ] PASS" in form
    assert "- Groundedness: [ ] PASS" in form
    assert "- Citation Correctness: [ ] PASS" in form


def test_corpus_chunking_uses_tokenizer_ids_and_token_overlap(tmp_path):
    class FakeTokenizer:
        def encode(self, text, **kwargs):
            assert kwargs == {"add_special_tokens": False, "truncation": False}
            return text.split()

        def decode(self, token_ids, **kwargs):
            return " ".join(token_ids)

    corpus = tmp_path / "corpus.json"
    write_json(corpus, [{"title": "News", "body": "a b c d e f g h"}])
    chunks = load_chunked_corpus(corpus, FakeTokenizer(), chunk_tokens=4, overlap_tokens=1)

    assert [chunk.text for chunk in chunks] == ["a b c d", "d e f g", "g h"]
    assert [chunk.id for chunk in chunks] == ["doc-0-c0", "doc-0-c3", "doc-0-c6"]
    assert chunks[1].metadata["chunk_token_start"] == 3
    assert chunks[1].metadata["chunk_token_end"] == 7


def test_float_verdict_rejected():
    with pytest.raises(JudgeProtocolError):
        validate_trace(["A"], [SimpleNamespace(statement="A", verdict=1.0, reason="")])


def test_harmless_punctuation_spacing_does_not_break_verdict_alignment():
    trace = validate_trace(
        ["The report is titled “Example…”."],
        [SimpleNamespace(statement="The report is titled “Example…” .", verdict=1, reason="")],
    )
    assert trace["score"] == 1.0


def test_acceptance_selection_excludes_formal_partitions():
    rows = [{"id": str(i), "question_type": "inference_query"} for i in range(600)]
    partition = create_splits(rows)
    selected = select_review(rows, partition, size=30, seed=10, purpose="acceptance")
    assert not set(selected["question_ids"]) & set(
        partition["smoke"] + partition["dev"] + partition["test"]
    )


def test_acceptance_selection_excludes_prior_review_ids():
    rows = [{"id": str(i), "question_type": "inference_query"} for i in range(700)]
    partition = create_splits(rows)
    prior = select_review(rows, partition, size=50, seed=10, purpose="acceptance")
    selected = select_review(
        rows,
        partition,
        size=50,
        seed=11,
        purpose="acceptance",
        exclude_ids=set(prior["question_ids"]),
    )
    assert not set(selected["question_ids"]) & set(prior["question_ids"])
    assert selected["additional_excluded_question_ids"] == sorted(prior["question_ids"])


def test_acceptance_selection_is_stratified_with_explicit_quotas():
    kinds = ("comparison_query", "inference_query", "temporal_query", "null_query")
    rows = [{"id": str(i), "question_type": kinds[i % len(kinds)]} for i in range(1000)]
    partition = create_splits(rows)
    quotas = {
        "comparison_query": 33,
        "inference_query": 32,
        "temporal_query": 23,
        "null_query": 12,
    }
    selected = select_review(
        rows,
        partition,
        size=100,
        seed=20261202,
        purpose="acceptance",
        quotas=quotas,
    )
    assert selected["stratum_sample"] == quotas
    assert len(selected["question_ids"]) == len(set(selected["question_ids"])) == 100


def test_historical_selection_ids_include_transitive_exclusions():
    records = [
        {
            "question_ids": ["new-1", "new-2"],
            "additional_excluded_question_ids": ["old-1", "old-2"],
        }
    ]
    assert historical_selection_ids(records) == {"new-1", "new-2", "old-1", "old-2"}


def test_regression_lists_new_failures_without_hiding_unresolved():
    before = [
        {"question_id": "q", "regression": {"status": "PASS"}},
        {"question_id": "q2", "regression": {"status": "FAIL"}},
    ]
    after = [
        {"question_id": "q", "regression": {"status": "FAIL"}},
        {"question_id": "q2", "regression": {"status": "UNRESOLVED"}},
    ]
    result = compare_regression(before, after)
    assert result["new_failures"][0]["question_id"] == "q"
    assert result["new_unresolved"][0]["question_id"] == "q2"

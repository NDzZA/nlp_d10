"""Offline integration of real FAISS/storage and fake provider calls."""

from __future__ import annotations

import argparse
import asyncio
import csv

import numpy as np
import pytest
import yaml

from nlp_final import cli
from nlp_final.config import load_config
from nlp_final.io import read_json, read_rows, write_json
from nlp_final.retrieval import BGERetriever
from nlp_final.validation import reliability


class OfflineEncoder:
    class Tokenizer:
        def encode(self, text, **kwargs):
            return text.split()

        def decode(self, token_ids, **kwargs):
            return " ".join(token_ids)

    tokenizer = Tokenizer()

    def encode(self, texts, **kwargs):
        return np.asarray(
            [[1.0, 0.0] if "Aster" in text else [0.0, 1.0] for text in texts], dtype="float32"
        )


class OfflineGenerator:
    def __init__(self, config):
        pass

    async def generate(self, question, hits):
        return "Aster acquired Northstar [1].", {"total_tokens": 10}

    async def aclose(self):
        pass


class OfflineJudge:
    def __init__(self, config, *, cache_enabled):
        self.events, self.api_events = [], []

    def prompt_config(self):
        return {"test": "offline Judge"}

    async def accuracy(self, question, response, reference):
        return {"score": 1.0}

    async def native_accuracy(self, question, response, reference):
        return {"score": 1.0}

    async def support(self, question, response, contexts):
        return {
            "score": 1.0,
            "statements": [response],
            "verdicts": [{"statement": response, "verdict": 1}],
        }

    async def aclose(self):
        pass


def arguments(action, config, **overrides):
    return argparse.Namespace(
        action=action,
        config=str(config),
        split="smoke",
        selection=None,
        runs=None,
        output=None,
        questions=None,
        splits=None,
        disable_cache=True,
        confirm_api_calls=True,
        **overrides,
    )


def test_complete_offline_workflow(tmp_path, monkeypatch):
    question_path = tmp_path / "questions.json"
    corpus_path = tmp_path / "corpus.json"
    rows = [
        {
            "query": f"Who acquired Northstar in case {i}?",
            "answer": "Aster",
            "question_type": "inference_query",
            "evidence_list": [{"title": "News"}],
        }
        for i in range(600)
    ]
    write_json(question_path, rows)
    write_json(corpus_path, [{"title": "News", "body": "Aster acquired Northstar."}])
    config = load_config("configs/baseline.yaml")
    config.update(
        questions=str(question_path),
        corpus=str(corpus_path),
        splits=str(tmp_path / "splits.json"),
        index=str(tmp_path / "index"),
        output=str(tmp_path / "runs"),
    )
    config_path = tmp_path / "baseline.yaml"
    config_path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(BGERetriever, "encoder", lambda self: OfflineEncoder())
    monkeypatch.setattr(cli, "QwenGenerator", OfflineGenerator)
    monkeypatch.setattr(cli, "Judge", OfflineJudge)
    for action in ("split", "index", "generate"):
        asyncio.run(cli.execute(arguments(action, config_path)))
    source = tmp_path / "runs/smoke.jsonl"
    assert len(read_rows(source)) == 20
    assert read_json(source.with_suffix(".manifest.json"))["status"] == "completed"
    with pytest.raises(ValueError, match="overwrite"):
        asyncio.run(cli.execute(arguments("generate", config_path)))
    eval_config = load_config("configs/evaluation.yaml", evaluation=True)
    eval_config["cache"] = str(tmp_path / "cache.sqlite3")
    eval_path = tmp_path / "evaluation.yaml"
    eval_path.write_text(yaml.safe_dump(eval_config))
    outputs = [tmp_path / "a.jsonl", tmp_path / "b.jsonl"]
    for output in outputs:
        args = arguments("evaluate", eval_path)
        args.questions, args.runs, args.output, args.splits = (
            str(question_path),
            str(source),
            str(output),
            str(tmp_path / "splits.json"),
        )
        asyncio.run(cli.execute(args))
        summary = read_json(output.with_suffix(".summary.json"))
        assert summary["regression"]["lower"] == 1.0
        assert not summary["cache_enabled"]
    source_manifest = source.with_suffix(".manifest.json")
    saved_manifest = tmp_path / "saved-generation-manifest.json"
    source_manifest.rename(saved_manifest)
    legacy_output = tmp_path / "legacy.jsonl"
    legacy_args = arguments("evaluate", eval_path, allow_legacy_runs=True)
    legacy_args.split = None
    legacy_args.questions, legacy_args.runs, legacy_args.output = (
        str(question_path),
        str(source),
        str(legacy_output),
    )
    asyncio.run(cli.execute(legacy_args))
    legacy_manifest = read_json(legacy_output.with_suffix(".manifest.json"))
    assert legacy_manifest["source_provenance"] == "legacy_unmanifested"
    saved_manifest.rename(source_manifest)
    human = tmp_path / "human.csv"
    with human.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["question_id", "answer", "groundedness", "citation_correctness"]
        )
        writer.writeheader()
        for row in read_rows(outputs[0]):
            writer.writerow(
                {
                    "question_id": row["question_id"],
                    "answer": "PASS",
                    "groundedness": "PASS",
                    "citation_correctness": "PASS",
                }
            )
    report = reliability(human, *outputs, eval_config)
    assert report["natural_sample_accepted"]
    answer_stats = report["metrics"]["answer"]["run_a"]
    assert answer_stats["human_pass_n"] == 20
    assert answer_stats["human_fail_n"] == 0
    assert answer_stats["agreement_wilson_95"]["upper"] <= 1

    partial_human = tmp_path / "partial-human.csv"
    with partial_human.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["question_id", "answer", "groundedness", "citation_correctness"]
        )
        writer.writeheader()
        for row in read_rows(outputs[0])[:-1]:
            writer.writerow(
                {
                    "question_id": row["question_id"],
                    "answer": "PASS",
                    "groundedness": "PASS",
                    "citation_correctness": "PASS",
                }
            )
    with pytest.raises(ValueError, match="match exactly"):
        reliability(partial_human, *outputs, eval_config)
    # Altered output cannot silently become independent acceptance evidence.
    with outputs[0].open("a") as handle:
        handle.write("{}\n")
    with pytest.raises(ValueError, match="truncated"):
        reliability(human, *outputs, eval_config)


def test_changed_corpus_invalidates_index(tmp_path):
    corpus = tmp_path / "corpus.json"
    write_json(corpus, [{"body": "new"}])
    index = tmp_path / "index"
    config = {
        "index": str(index),
        "corpus": str(corpus),
        "embedding": "model",
        "chunk_tokens": 256,
        "overlap_tokens": 32,
    }
    write_json(index / "manifest.json", {"config": config, "corpus_hash": "outdated"})
    with pytest.raises(ValueError, match="Corpus changed"):
        cli.validate_index(config)

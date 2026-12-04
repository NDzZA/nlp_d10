from __future__ import annotations

import asyncio

import pytest

from nlp_final.io import digest, read_json, read_rows
from nlp_final.models import Run
from nlp_final.team import write_system_run


class FakeSystem:
    def __init__(self, config):
        self.config = config

    async def run(self, question_id, question):
        return Run(question_id, question, "offline answer", [], 1.0, digest(self.config))


class FailingSystem:
    async def run(self, question_id, question):
        raise RuntimeError("local provider detail")


def test_teammate_writer_produces_verified_manifest(tmp_path):
    questions = [{"id": "q-1", "query": "Question one?"}]
    config = {"system": "fake", "version": 1}
    output = tmp_path / "smoke.jsonl"
    asyncio.run(
        write_system_run(
            FakeSystem(config),
            questions=questions,
            question_ids=["q-1"],
            output=output,
            system_id="fake-v1",
            config=config,
            metadata={"split": "smoke"},
        )
    )
    rows = read_rows(output)
    manifest = read_json(output.with_suffix(".manifest.json"))
    assert manifest["status"] == "completed"
    assert manifest["question_ids"] == ["q-1"]
    assert manifest["run_hash"] == digest(rows)
    assert rows[0]["question"] == "Question one?"


def test_teammate_writer_rejects_config_mismatch(tmp_path):
    questions = [{"id": "q-1", "query": "Question one?"}]
    with pytest.raises(ValueError, match="config_hash"):
        asyncio.run(
            write_system_run(
                FakeSystem({"different": True}),
                questions=questions,
                question_ids=["q-1"],
                output=tmp_path / "bad.jsonl",
                system_id="fake-v1",
                config={"system": "declared"},
            )
        )


def test_teammate_writer_preserves_system_failures_as_rows(tmp_path):
    config = {"system": "failing"}
    output = tmp_path / "failed.jsonl"
    asyncio.run(
        write_system_run(
            FailingSystem(),
            questions=[{"id": "q-1", "query": "Question one?"}],
            question_ids=["q-1"],
            output=output,
            system_id="failing-v1",
            config=config,
        )
    )
    row = read_rows(output)[0]
    assert row["answer"] == ""
    assert row["trace"]["system_error"]["type"] == "RuntimeError"
    assert "local provider detail" not in row["trace"]["system_error"]["message"]

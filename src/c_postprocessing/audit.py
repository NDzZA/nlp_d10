"""Offline audit of paired generation provenance, evidence and revision boundaries."""

from __future__ import annotations

import argparse

from c_postprocessing.prompts import VERSION
from nlp_final.config import PROJECT_ROOT
from nlp_final.io import digest, read_json, read_rows
from nlp_final.models import Run


def audit(source_path, split):
    source = read_rows(source_path)
    ids = read_json(PROJECT_ROOT / "data/splits.json")[split]
    assert [r["question_id"] for r in source] == ids
    report = {}
    for variant in ["c0", "c1", "c2", "c3"]:
        path = PROJECT_ROOT / f"outputs/c_postprocessing/{VERSION}/{variant}/{split}.jsonl"
        rows = read_rows(path)
        manifest = read_json(path.with_suffix(".manifest.json"))
        assert manifest["status"] == "completed"
        assert manifest["run_hash"] == digest(rows)
        assert manifest["upstream_run_hash"] == digest(source)
        assert manifest["question_ids"] == [r["question_id"] for r in rows] == ids
        errors = 0
        for before, after in zip(source, rows, strict=True):
            Run.from_dict(after)
            assert before["hits"] == after["hits"]
            assert before["question"] == after["question"]
            assert after["config_hash"] == digest(manifest["config"])
            trace = after["trace"]["c_postprocessing"]
            assert trace["draft"] == before["answer"]
            assert trace["final"] == after["answer"]
            stages = trace["stages"]
            expected = {
                "c0": set(),
                "c1": {"critic"},
                "c2": {"repair"},
                "c3": {"critic", "repair"},
            }[variant]
            assert set(stages) == expected
            preceding = before["answer"]
            for name in ["critic", "repair"]:
                if name not in stages:
                    continue
                stage = stages[name]
                assert stage["input_answer"] == preceding
                preceding = stage["output_answer"]
                if stage["action"] == "ERROR_KEEP_PREVIOUS":
                    errors += 1
                    assert stage["output_answer"] == stage["input_answer"]
            assert preceding == after["answer"]
            assert after["latency_ms"] == before["latency_ms"] + trace["c_latency_ms"]
        report[variant] = {"rows": len(rows), "errors": errors, "run_hash": digest(rows)}
    return report


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--split", choices=["smoke", "dev", "test"], required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.source, args.split), indent=2))


if __name__ == "__main__":
    main()

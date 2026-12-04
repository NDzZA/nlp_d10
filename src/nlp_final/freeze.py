"""Offline verification for the committed pre-Test experiment freeze."""

from __future__ import annotations

from nlp_final.config import PROJECT_ROOT, load_config
from nlp_final.io import digest, file_digest, read_json
from nlp_final.prompts import SYSTEM_PROMPT

FREEZE_PATH = PROJECT_ROOT / "configs/experiment_freeze.json"


def verify_freeze() -> None:
    freeze = read_json(FREEZE_PATH)
    errors = []

    for relative, expected in freeze["file_sha256"].items():
        path = PROJECT_ROOT / relative
        actual = file_digest(path) if path.is_file() else None
        if actual != expected:
            errors.append(f"{relative}: expected file hash {expected}, got {actual}")

    semantic = {
        "baseline_config": digest(load_config("configs/baseline.yaml")),
        "evaluation_config": digest(load_config("configs/evaluation.yaml", evaluation=True)),
        "smoke_config": digest(load_config("configs/smoke/qwen38flash.yaml")),
        "dev_topk4_config": digest(load_config("configs/dev/topk4.yaml")),
        "dev_topk6_config": digest(load_config("configs/dev/topk6.yaml")),
        "dev_topk10_config": digest(load_config("configs/dev/topk10.yaml")),
        "splits": digest(read_json(PROJECT_ROOT / "data/splits.json")),
        "generation_prompt": digest(SYSTEM_PROMPT),
    }
    for name, expected in freeze["semantic_sha256"].items():
        if semantic.get(name) != expected:
            errors.append(f"{name}: expected semantic hash {expected}, got {semantic.get(name)}")

    splits = read_json(PROJECT_ROOT / "data/splits.json")
    selected = splits["smoke"] + splits["dev"] + splits["test"]
    actual_sizes = {name: len(splits[name]) for name in ("smoke", "dev", "test")}
    if actual_sizes != freeze["split_sizes"]:
        errors.append(f"split sizes: expected {freeze['split_sizes']}, got {actual_sizes}")
    if len(selected) != len(set(selected)):
        errors.append("split IDs overlap or contain duplicates")
    if load_config("configs/baseline.yaml")["top_k"] != freeze["selected_baseline"]["top_k"]:
        errors.append("baseline Top-K differs from the frozen Dev selection")

    if errors:
        raise ValueError("Experiment freeze verification failed:\n- " + "\n- ".join(errors))

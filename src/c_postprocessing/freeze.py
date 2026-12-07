"""Select C on Dev only, and record immutable hashes before team Test coordination."""

from __future__ import annotations

from datetime import UTC, datetime

from c_postprocessing import prompts
from nlp_final.config import PROJECT_ROOT
from nlp_final.io import digest, file_digest, read_json, write_json


def choose_variant(variants):
    if set(variants) != {"c0", "c1", "c2", "c3"}:
        raise ValueError("All four complete Dev ablations are required")
    baseline = variants["c0"]
    eligible = [v for v in variants if variants[v]["answer"]["PASS"] >= baseline["answer"]["PASS"]]
    module_count = {"c0": 0, "c1": 1, "c2": 1, "c3": 2}
    selected = min(
        eligible,
        key=lambda v: (
            -variants[v]["regression"]["pass"],
            module_count[v],
            variants[v]["components"]["mean_c_latency_ms"],
            v,
        ),
    )
    return selected


def main():
    path = PROJECT_ROOT / "configs/c_postprocessing_freeze.json"
    if path.exists():
        raise ValueError("C freeze already exists; do not overwrite a pre-Test decision")
    root = PROJECT_ROOT / "outputs/c_postprocessing" / prompts.VERSION
    result_path = root / "reports/dev.ablation.json"
    variants = read_json(result_path)["variants"]
    selected = choose_variant(variants)
    files = [p for p in (PROJECT_ROOT / "src/c_postprocessing").glob("*.py")]
    files += [PROJECT_ROOT / "configs/c_postprocessing_plan.json"]
    record = {
        "status": "frozen",
        "version": prompts.VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "selected_variant": selected,
        "test_variants": ["c0", "c1", "c2", "c3"],
        "team_test_coordination": "pending_confirmation_of_all_systems_frozen",
        "selection_policy": read_json(PROJECT_ROOT / "configs/c_postprocessing_plan.json")[
            "selection_policy"
        ],
        "prompt_hashes": {"critic": digest(prompts.CRITIC), "repair": digest(prompts.REPAIR)},
        "source_sha256": {p.relative_to(PROJECT_ROOT).as_posix(): file_digest(p) for p in files},
        "dev_result_sha256": file_digest(result_path),
        "dev_generation_manifests": {
            v: file_digest(root / v / "dev.manifest.json") for v in variants
        },
        "dev_evaluation_manifests": {
            v: file_digest(root / v / "dev.evaluation.manifest.json") for v in variants
        },
        "dev_counts": {
            v: {
                "answer_pass": s["answer"]["PASS"],
                "strict_pass": s["regression"]["pass"],
                "strict_unresolved": s["regression"]["unresolved"],
                "stage_errors": s["components"]["stage_errors"],
            }
            for v, s in variants.items()
        },
        "baseline_freeze_sha256": file_digest(PROJECT_ROOT / "configs/experiment_freeze.json"),
        "test_outputs_read_for_selection": False,
    }
    write_json(path, record)
    print(f"C Dev selection frozen: {selected}; final team Test coordination remains pending")


if __name__ == "__main__":
    main()

"""Freeze a stratified Test 600 before the first formal Test run; no API calls."""

from __future__ import annotations

from nlp_final.config import PROJECT_ROOT
from nlp_final.data import extend_test_split, load_questions, validate_splits
from nlp_final.io import digest, read_json, write_json
from nlp_final.review import historical_selection_ids


def main() -> None:
    current_path = PROJECT_ROOT / "data/splits.json"
    archive_path = PROJECT_ROOT / "data/splits_test300_v1.json"
    selection_path = PROJECT_ROOT / "reviews/v153_acceptance100_20261203_selection.json"
    rows = load_questions(PROJECT_ROOT / "data/raw/MultiHopRAG.json")
    current = read_json(current_path)
    original = read_json(archive_path) if archive_path.exists() else current
    validate_splits(original, rows)
    if original["version"] != "splits-v1":
        raise ValueError("Archived split must be the original 300-question partition")
    selection = read_json(selection_path)
    if (
        selection.get("purpose") != "acceptance"
        or selection.get("dataset_hash") != digest(rows)
        or selection.get("partition_hash") != digest(original)
    ):
        raise ValueError("Historical selection does not match the original partition")
    excluded_ids = historical_selection_ids([selection])
    reserved = set(original["smoke"] + original["dev"] + original["test"])
    if current["version"] == "splits-v1":
        # Before first freeze, account for every locally retained generation/Judge run.
        for path in sorted((PROJECT_ROOT / "outputs").rglob("*.manifest.json")):
            run_ids = set(read_json(path).get("question_ids", []))
            unknown = run_ids - reserved - excluded_ids
            if unknown:
                raise ValueError(f"Untracked debug/acceptance IDs in {path}: {len(unknown)}")

    extended = extend_test_split(rows, original, excluded_ids=excluded_ids, seed=20261204)
    extended["test_extension"]["historical_selection_hash"] = digest(selection)
    if current["version"] == "splits-v2-test600":
        if current != extended:
            raise ValueError("Frozen Test 600 differs from the deterministic reconstruction")
        print(f"Verified frozen Test 600: {digest(current)}")
        return
    if current != original:
        raise ValueError("Current split differs from the archived original partition")
    if archive_path.exists():
        if read_json(archive_path) != original:
            raise ValueError("Archived original split differs from the current split")
    else:
        write_json(archive_path, original)
    write_json(current_path, extended)
    print(f"Frozen {len(extended['test'])} Test IDs in {current_path}")
    print(f"Original split archived at {archive_path}")
    print(f"Split hash: {digest(extended)}")
    print(f"Test extension strata: {extended['test_extension']['extension_strata']}")


if __name__ == "__main__":
    main()

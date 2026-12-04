#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python_bin=".venv/bin/python"
stage="outputs/.dev_topk_rerun"

if [[ ! -x "$python_bin" ]]; then
  printf 'Missing %s; create/activate the project environment first.\n' "$python_bin" >&2
  exit 1
fi
if [[ -e "$stage" ]]; then
  printf 'Staging directory already exists: %s. Inspect it before retrying.\n' "$stage" >&2
  exit 1
fi
mkdir -p "$stage"

for k in 4 6 10; do
  generation="$stage/topk${k}/dev.jsonl"
  evaluation="$stage/evaluation/topk${k}_dev.jsonl"
  printf 'Generating Dev 180 with Top-K=%s\n' "$k"
  "$python_bin" -m nlp_final.cli generate \
    --config "configs/dev/topk${k}.yaml" \
    --split dev \
    --output "$generation" \
    --confirm-api-calls
  printf 'Evaluating Dev 180 with Top-K=%s (fresh Judge calls)\n' "$k"
  "$python_bin" -m nlp_final.cli evaluate \
    --config configs/evaluation.yaml \
    --split dev \
    --runs "$generation" \
    --output "$evaluation" \
    --disable-cache \
    --confirm-api-calls
done

# Validate every staged run before replacing any prior result.
"$python_bin" - <<'PY'
from pathlib import Path

from nlp_final.config import load_config
from nlp_final.io import digest, read_json, read_rows, write_json

stage = Path("outputs/.dev_topk_rerun")
dev_ids = read_json("data/splits.json")["dev"]
evaluation_config_hash = digest(load_config("configs/evaluation.yaml", evaluation=True))
prompt_hashes = set()
judge_prompt_hashes = set()
results = {}
for k in (4, 6, 10):
    generation = stage / f"topk{k}/dev.jsonl"
    evaluation = stage / f"evaluation/topk{k}_dev.jsonl"
    generation_rows = read_rows(generation)
    evaluation_rows = read_rows(evaluation)
    generation_manifest = read_json(generation.with_suffix(".manifest.json"))
    evaluation_manifest = read_json(evaluation.with_suffix(".manifest.json"))
    evaluation_summary = read_json(evaluation.with_suffix(".summary.json"))
    assert len(generation_rows) == len(evaluation_rows) == len(dev_ids) == 180
    assert [row["question_id"] for row in generation_rows] == dev_ids
    assert [row["question_id"] for row in evaluation_rows] == dev_ids
    assert generation_manifest["status"] == evaluation_manifest["status"] == "completed"
    assert evaluation_summary["status"] == "completed"
    assert generation_manifest["question_ids"] == evaluation_manifest["question_ids"] == dev_ids
    assert generation_manifest["config_hash"] == digest(load_config(f"configs/dev/topk{k}.yaml"))
    assert evaluation_manifest["config_hash"] == evaluation_config_hash
    assert generation_manifest["run_hash"] == digest(generation_rows)
    assert evaluation_manifest["run_hash"] == digest(generation_rows)
    assert evaluation_manifest["source_manifest_hash"] == digest(generation_manifest)
    # The evaluator hashes its in-memory integer support keys before JSONL turns
    # them into strings. Reconstruct that representation for this legacy hash.
    for row in evaluation_rows:
        support = row.get("citation_correctness", {}).get("support")
        if isinstance(support, dict):
            row["citation_correctness"]["support"] = {
                int(key): value for key, value in support.items()
            }
    assert evaluation_summary["evaluation_hash"] == digest(evaluation_rows)
    prompt_hashes.add(generation_manifest["generation_prompt_hash"])
    judge_prompt_hashes.add(evaluation_manifest["judge_prompt_hash"])
    results[str(k)] = {
        "n": 180,
        "regression_pass": evaluation_summary["regression"]["pass"],
        "answer_pass": evaluation_summary["answer"]["PASS"],
        "evidence_recall_mean": evaluation_summary["evidence_recall"]["mean"],
        "generation_latency_p50_ms": evaluation_summary["latency_ms"]["p50"],
        "generation_run_hash": generation_manifest["run_hash"],
        "evaluation_hash": evaluation_summary["evaluation_hash"],
        "generation_config_hash": generation_manifest["config_hash"],
        "judge_config_hash": evaluation_manifest["config_hash"],
    }
assert len(prompt_hashes) == len(judge_prompt_hashes) == 1

for k in (4, 6, 10):
    staged_generation = stage / f"topk{k}/dev.jsonl"
    final_generation = Path(f"outputs/generator_comparison/qwen38flash/topk{k}/dev.jsonl")
    staged_evaluation = stage / f"evaluation/topk{k}_dev.jsonl"
    final_evaluation = Path(f"outputs/generator_comparison/evaluation/qwen38flash_topk{k}_dev.jsonl")
    final_generation.parent.mkdir(parents=True, exist_ok=True)
    final_evaluation.parent.mkdir(parents=True, exist_ok=True)
    for source, target in (
        (staged_generation, final_generation),
        (staged_generation.with_suffix(".manifest.json"), final_generation.with_suffix(".manifest.json")),
        (staged_evaluation, final_evaluation),
        (staged_evaluation.with_suffix(".manifest.json"), final_evaluation.with_suffix(".manifest.json")),
        (staged_evaluation.with_suffix(".summary.json"), final_evaluation.with_suffix(".summary.json")),
    ):
        source.replace(target)
    staged_generation.parent.rmdir()
(stage / "evaluation").rmdir()
stage.rmdir()

write_json(
    "reports/dev_topk_ablation_latest.json",
    {
        "split": "dev",
        "question_ids_hash": digest(dev_ids),
        "generation_prompt_hash": next(iter(prompt_hashes)),
        "judge_prompt_hash": next(iter(judge_prompt_hashes)),
        "runs": results,
    },
)
reliability = read_json(
    "outputs/generator_comparison/qwen38flash_acceptance100_20261203_reliability.json"
)
lines = [
    "# 当前基线结果",
    "",
    "## Judge 独立验收（100 题）",
    "",
    "| 指标 | Judge A 人机一致率 | Judge B 人机一致率 | 两轮一致率 | 有效样本量 |",
    "|---|---:|---:|---:|---:|",
]
for name, title in (
    ("answer", "Answer"),
    ("groundedness", "Groundedness"),
    ("citation_correctness", "Citation Correctness"),
):
    item = reliability["metrics"][name]
    lines.append(
        f"| {title} | {item['run_a']['agreement']:.2%} | "
        f"{item['run_b']['agreement']:.2%} | {item['repeat_agreement']:.2%} | "
        f"{item['run_a']['effective_n']} |"
    )
lines.extend(
    [
        "",
        "两轮均通过当前 90% 可靠性门槛；完整混淆矩阵、Kappa 和置信区间",
        "见本地 `outputs/generator_comparison/qwen38flash_acceptance100_20261203_reliability.json`。",
        "",
        "## 最新 Dev 180 Top-K 消融",
        "",
        "| Top-K | 严格综合通过 | Answer PASS | Gold Evidence Recall@K | 生成延迟 p50 |",
        "|---:|---:|---:|---:|---:|",
    ]
)
for k in (4, 6, 10):
    item = results[str(k)]
    lines.append(
        f"| {k} | {item['regression_pass']}/180 | {item['answer_pass']}/180 | "
        f"{item['evidence_recall_mean']:.2%} | {item['generation_latency_p50_ms']:.0f} ms |"
    )
lines.extend(
    [
        "",
        "三组使用相同 Dev 题目、Qwen Prompt、DeepSeek Judge，且 Judge 缓存关闭。",
        "完整逐题 JSONL、manifest 和 summary 保存在本地 `outputs/generator_comparison/`。",
        "精简数值和运行哈希见 `reports/dev_topk_ablation_latest.json`。",
        "Test 600 尚未运行；Dev 结果不能代替最终 Test 性能。",
        "",
    ]
)
Path("reports/current_results.md").write_text("\n".join(lines), encoding="utf-8")
print("Completed and promoted fresh K4/K6/K10 Dev results.")
print("Summary: reports/dev_topk_ablation_latest.json")
PY

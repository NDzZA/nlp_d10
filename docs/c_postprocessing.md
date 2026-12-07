# C: critic and citation repair

Implementation: `src/c_postprocessing/`. Both public interfaces in
`nlp_final.interfaces` are implemented; `PostprocessedSystem` also wraps any
live A/B `RAGSystem` or saved generation `Run` records. It requires no local
embedding model, FAISS import or GPU.

## Protocol

| ID | Critic | Citation repair |
|---|---|---|
| c0 | off | off |
| c1 | on | off |
| c2 | off | on |
| c3 | on | on, after critic |

The upstream draft and every ordered hit are reused verbatim across ablations.
Question, draft and displayed evidence are the only model inputs. Gold answers,
gold evidence, question types and evaluator decisions cannot enter the modules.
The critic makes at most one revision; repair makes at most one pass. No new
retrieval or outside tools are available. Repair may remove unsupported optional
content but may not add facts. An unsupported essential answer uses the existing
exact `nlp_final.prompts.REFUSAL`. Critic can reconsider an upstream refusal only
when all necessary evidence is actually present; repair alone skips refusals.

The Qwen provider uses the same model as A: `qwen3.8-flash`, thinking disabled,
temperature 0, max output 1536. JSON output is schema-validated; invalid actions,
changed KEEP answers and invented citation IDs are rejected. Component errors
preserve the preceding answer and are recorded as `ERROR_KEEP_PREVIOUS`, never
silently removed. The shared final evaluator is unchanged: DeepSeek Flash with
`configs/evaluation.yaml` and A's frozen prompt/protocol.

Prompt v1 was an interface smoke trial. Some responses omitted the mandatory
answer field after overly long diagnostic text. Version v2 requires answer first
and short issue notes. Smoke is used for engineering validation only; no model or
quality selection is based on Smoke results. Historical Smoke uses Top-6;
formal Dev/Test use A's selected Top-10.

## Run

Use the same installed dependencies as A (`pip install -e '.[dev]'`), and fill
local `.env` according to `.env.example`. Never commit `.env` or per-question
artifacts. On this checkout a helper Python environment is available, but its
editable install points at an older handoff: set `PYTHONPATH` to this checkout's
`src` or install the current checkout in a dedicated environment before running.

```powershell
$env:PYTHONPATH = Join-Path (Get-Location).Path 'src'
python -m c_postprocessing.runner generate `
  --source outputs/baseline_inputs/a_20261203/dev.jsonl `
  --split dev --variants c0 c1 c2 c3 --confirm-api-calls
python -m c_postprocessing.runner evaluate `
  --split dev --variants c0 c1 c2 c3 --concurrency 2 --confirm-api-calls
python -m c_postprocessing.report --split dev
```

Each variant writes complete ordered JSONL and a verified completed manifest
under `outputs/c_postprocessing/<version>/<variant>/`. Evaluation creates
`.evaluation.jsonl`, manifest and summary in the same directory. Source hash,
config hash, split, prompts, model, draft, intermediate answers, reasons, usage,
latencies and component failures are retained. Completed outputs are never
overwritten. Partial JSONL checkpoints and SQLite responses allow resumption;
the runner refuses mismatched configurations and source hashes.

All variants including C0 are evaluated with the same current judge and shared
evaluation cache. This avoids mixing A's historical scores with a current judge
run. A's generation is reused; baseline answers are not regenerated. A's supplied
evaluation files remain intact as historical reference. Native AnswerAccuracy
diagnostics are also retained as required by the current shared evaluator.

The API ledger `artifacts/c_api_costs.jsonl` reserves a conservative request bound
before network calls and settles recorded token usage afterwards. Cumulative cap
defaults to CNY 100. Token prices assume Beijing Qwen input/output 0.8/2.7 CNY per
million and DeepSeek peak input/output 2/8 CNY per million; cache discounts and
free credits are ignored. Failed transports keep their reservation. Console bills
are authoritative. Run one experiment runner at a time so the ledger has one owner.

## Latency and cost interpretation

End-to-end latency is a replay-based estimate: A's saved upstream latency plus C
stage durations. Cached stages reuse the original API duration for ablation
comparability; local replay wall time and actual new API calls are recorded
separately. C3 can reuse C1's critic output, and identical repair/judge inputs can
reuse cached responses. Therefore incremental spending is lower than independently
rerunning every ablation. Report both cache behavior and logical stage work.

Groundedness and citation percentages exclude refusals/N/A and unresolved rows;
include their applicable counts and use Answer plus strict regression as primary
comparison. Never treat a reduced applicable denominator as quality improvement.
Unresolved and system/component failures remain visible in the result tables.

## Test and B integration

Select and freeze C configurations on Dev before reading Test generation records.
`configs/c_postprocessing_freeze.json` is the Test gate. No Test question-level
outputs may drive prompt changes. Final FULL integration additionally requires B's
selected frozen configuration/results; its absence does not block C's A0 ablations.

```python
from c_postprocessing import CitationRepairer, Critic, PostprocessedSystem

full_system = PostprocessedSystem(
    upstream=b_system,
    config=full_config,
    critic=Critic(qwen_json_provider),
    repairer=CitationRepairer(qwen_json_provider),
)
# Use nlp_final.team.write_system_run to serialize FULL outputs.
```

All evidence visible to C must already be in the upstream `Run.hits`; C preserves
IDs, question identity and those hits. It does not rerun B planning/retrieval.
Close the Qwen provider after use. Independently inspect representative gains,
losses and unchanged failures before making human correctness claims.

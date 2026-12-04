# D10 RAG Evaluation Protocol — v1.5.3 final

## Current scope

The only formal experiment chain is Qwen3.8-Flash generation with DeepSeek Flash as
the independent Judge. The Generator and Judge disable thinking and use temperature
zero. The Generator output ceiling is 1536 tokens; Judge structured outputs use 2048.
Ragas is pinned to 0.4.4.

The fixed experiment uses MultiHop-RAG with a stratified Smoke 20 / Dev 180 / Test
600 partition. Independent Judge acceptance samples are selected outside those
partitions and all prior acceptance samples. Smoke is for debugging, Dev is for
configuration selection and ablation, and Test runs once after the system freezes.

Classical A0 uses BAAI/bge-base-en-v1.5, normalized vectors, FAISS IndexFlatIP,
256-token chunks, 32-token overlap and one Qwen generation call. The public
`baseline-cited-v3` prompt produces visible English answers with inline passage IDs.
The exact refusal is:

`The provided evidence is insufficient to answer the question.`

## Metrics and boundaries

| Metric | Input | Strict pass |
|---|---|---|
| Answer Correctness | question, complete response without IDs, reference | structured verdict PASS |
| Native AnswerAccuracy | same reference-only inputs | diagnostic only |
| Groundedness | neutral extraction question, response, complete displayed evidence | all extracted claims supported |
| Citation Validity | response and displayed passage IDs | all IDs legal and syntax valid |
| Citation Correctness | cited sentence and only its cited passage group | all evaluable cited units supported |
| Citation Completeness | frozen sentence/citation mapping | every factual unit has supporting citations |
| Gold Evidence Recall@K | Gold titles and retrieved titles | diagnostic only |
| Regression | Answer, Groundedness and Citation Pass | all required gates PASS |

Answer evaluates semantic correctness against the reference and does not read
retrieval evidence. Groundedness reads the complete displayed evidence but never the
reference or Gold evidence. Citation Correctness reads only the cited subset for that
sentence. Evidence from uncited passages cannot be used to rescue Citation
Correctness.

The answer and its explanation are both response claims. A supported explanation is
not evidence for an unsupported direct conclusion. A truthful statement about missing
information may be grounded when it accurately describes the displayed collection,
but it does not make an incorrect or incomplete direct answer pass Answer.

Citation parsing uses sentence/newline segmentation with abbreviation, decimal and
closing-quote handling. All IDs in one sentence are pooled and bound to the entire
sentence. Their union must support every factual claim and conclusion in that
sentence. An uncited factual sentence is handled by Completeness. Citation Pass
requires Validity, Correctness and Completeness.

Statement Extraction and NLI retain the Ragas native prompt bodies. The final
configuration uses a neutral extraction question, evidence scope markers and the
minimal general evidence addendum. No Few-shot examples, entity rules, historical
question IDs, string-matching verdicts or voting are permitted.

## Status and errors

Metric states are PASS, FAIL, UNRESOLVED and N/A. A known FAIL makes Regression FAIL;
otherwise a required UNRESOLVED makes it UNRESOLVED. Correct pure refusal on a null
query passes Answer and Regression. Pure refusals have Groundedness and Citation N/A.
Wrong refusal on an answerable query fails Answer and Regression.

Groundedness/Citation API or structured-output failure receives at most one extra
attempt. A valid semantic FAIL is never retried. Empty statements, duplicate or
misaligned statements/verdicts and non-finite outputs are UNRESOLVED. No failed or
unresolved sample may be silently removed.

## Reliability protocol

Independent human labels must be completed without viewing Judge labels or reasons.
Two Judge repeats use the exact same saved generation/evidence file and identical
configuration. Both repeats disable the local Judge cache.

For Answer, Groundedness and Citation Correctness separately report:

- valid and effective sample size;
- human/Judge confusion matrix;
- agreement and Wilson 95% interval;
- Cohen's Kappa;
- repeat agreement and Wilson 95% interval;
- FPR and FNR as diagnostics only.

Current acceptance criteria:

- human agreement at least 90% in each Judge repeat;
- repeat agreement at least 90%;
- Groundedness and Citation Correctness each have at least 15 applicable answered
  samples;
- no unresolved automatic result for a human-applicable sample.

Confidence intervals and FPR/FNR must be reported but are not additional pass/fail
gates. These thresholds are the project criterion for forthcoming Dev/Test; they are
not a claim of universal Judge validity.

## Retained independent acceptance

The retained selection uses seed 20261203 and quotas Comparison 33, Inference 32,
Temporal 23 and Null 12. It has zero overlap with Smoke, Dev, Test and earlier
acceptance selections. Both Judge runs used the same Qwen generation hash, the same
Judge configuration/prompt hash and disabled cache.

| Metric | Judge A agreement | Judge B agreement | Repeat agreement | Effective N |
|---|---:|---:|---:|---:|
| Answer | 99.00% | 99.00% | 100.00% | 100 |
| Groundedness | 91.84% | 91.84% | 95.92% | 49 |
| Citation Correctness | 90.70% | 90.70% | 90.70% | 43 |

All three metrics satisfy the current criteria and the saved report records
`natural_sample_accepted: true`. The batch is now revealed and cannot be used for
model selection, Prompt tuning, evaluator modification or another unseen acceptance
claim.

## Experiment freeze

Dev Top-k 4/6/10 changed only Top-k. In the latest complete rerun, strict Regression
passes were 33/38/39 out of 180. The predeclared rule chose Top-k 10: its one-question
lead over Top-k 6 invoked the Answer tie-break (104 versus 88 passes). Generator, prompt,
corpus, chunking, embedding, Judge, metrics and aggregation remain fixed.

Before any Test execution, the original Test 300 IDs and order were preserved in
`data/splits_test300_v1.json` and as the first 300 IDs in `data/splits.json`. A fixed
seed (20261204) selected 300 additional, disjoint questions with whole-Test strata
matching the original dataset proportions. The extension excluded all Smoke, Dev,
original Test, latest Judge acceptance and retained historical review/debug IDs.
The split manifest records the parent and extension hashes, strata and exclusion
closure. This changes the experiment sample size, not the evaluator protocol or
historical acceptance records. All three systems use the same Test 600 IDs and order.

Select on Dev only. Test runs once after the baseline and B/C module interfaces freeze.
Any future reliability audit must use a
new preselected sample and preserve its original human labels and both independent
Judge logs.


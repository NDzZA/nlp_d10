# C postprocessing ablations — test

Version: `c-evidence-review-v2`. C0 = neither module; C1 = critic; C2 = citation repair;
C3 = critic then repair. All use Qwen `qwen3.8-flash` (non-thinking, temperature 0,
max output 1536). Shared judge: `deepseek-flash`, frozen A evaluation config.

| Variant | Answer PASS / all | Strict regression PASS / all | Grounded PASS / resolved applicable | Citation PASS / resolved applicable | Strict unresolved | Changed answers | Stage errors | Mean end-to-end seconds |
|---|---|---|---|---|---|---|---|---|
| c0 | 349/600 (58.17%) | 126/600 (21.00%) | 167/359 | 70/359 | 0 | 0 | 0 | 1.58 |
| c1 | 359/600 (59.83%) | 129/600 (21.50%) | 175/349 | 70/349 | 0 | 65 | 5 | 3.02 |
| c2 | 342/600 (57.00%) | 130/600 (21.67%) | 174/337 | 75/337 | 0 | 41 | 11 | 2.55 |
| c3 | 356/600 (59.33%) | 131/600 (21.83%) | 179/346 | 73/346 | 0 | 76 | 13 | 3.93 |

Groundedness/citation denominators exclude refusals, N/A and unresolved outcomes;
their counts must be read together with Answer and strict regression scores.
Strict unresolved rows remain in the total denominator. Component errors keep
the previous answer and are counted explicitly above. Results are automated
judge outcomes, not independently human-validated correctness labels.

No retrieval/generation was rerun: every variant uses exactly the same saved A0
draft and ordered evidence. C0 is rescored through the identical current judge
and cache used for C1–C3. Reported end-to-end latency = A's saved upstream latency
+ measured C stage latency, with original stage duration reused on cache hits;
this is a replay-based estimate, not a new simultaneous live benchmark.

Conservative cumulative API ledger estimate (all C runs, including previous splits):
**CNY 36.1927**. Input cache discounts/free credits are ignored; DeepSeek
uses peak rates, and unsuccessful HTTP attempts retain a cost reservation.
Console bills determine the exact charge. Prior connectivity probes are excluded.
Per-stage API-call counts include validated responses only; the global ledger
also includes calls whose outputs failed validation, plus failed HTTP attempts.

Paired gains/losses, complete counts and hashes: `test.ablation.json`.
Inspectable before/after cases (local only): `test.cases.json`.

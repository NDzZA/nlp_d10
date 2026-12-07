# C postprocessing ablations — dev

Version: `c-evidence-review-v2`. C0 = neither module; C1 = critic; C2 = citation repair;
C3 = critic then repair. All use Qwen `qwen3.8-flash` (non-thinking, temperature 0,
max output 1536). Shared judge: `deepseek-flash`, frozen A evaluation config.

| Variant | Answer PASS / all | Strict regression PASS / all | Grounded PASS / resolved applicable | Citation PASS / resolved applicable | Strict unresolved | Changed answers | Stage errors | Mean end-to-end seconds |
|---|---|---|---|---|---|---|---|---|
| c0 | 104/180 (57.78%) | 40/180 (22.22%) | 55/105 | 25/106 | 0 | 0 | 0 | 1.57 |
| c1 | 106/180 (58.89%) | 40/180 (22.22%) | 56/103 | 25/103 | 0 | 19 | 2 | 2.98 |
| c2 | 100/180 (55.56%) | 40/180 (22.22%) | 55/101 | 25/101 | 0 | 9 | 1 | 2.50 |
| c3 | 106/180 (58.89%) | 40/180 (22.22%) | 57/103 | 25/103 | 0 | 21 | 2 | 3.88 |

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
**CNY 5.5850**. Input cache discounts/free credits are ignored; DeepSeek
uses peak rates, and unsuccessful HTTP attempts retain a cost reservation.
Console bills determine the exact charge. Prior connectivity probes are excluded.
Per-stage API-call counts include validated responses only; the global ledger
also includes calls whose outputs failed validation, plus failed HTTP attempts.

Paired gains/losses, complete counts and hashes: `dev.ablation.json`.
Inspectable before/after cases (local only): `dev.cases.json`.

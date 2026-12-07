# C postprocessing ablations — smoke

Version: `c-evidence-review-v2`. C0 = neither module; C1 = critic; C2 = citation repair;
C3 = critic then repair. All use Qwen `qwen3.8-flash` (non-thinking, temperature 0,
max output 1536). Shared judge: `deepseek-flash`, frozen A evaluation config.

| Variant | Answer PASS / all | Strict regression PASS / all | Grounded PASS / resolved applicable | Citation PASS / resolved applicable | Strict unresolved | Changed answers | Stage errors | Mean end-to-end seconds |
|---|---|---|---|---|---|---|---|---|
| c0 | 10/20 (50.00%) | 3/20 (15.00%) | 4/10 | 1/10 | 0 | 0 | 0 | 1.11 |
| c1 | 10/20 (50.00%) | 3/20 (15.00%) | 4/9 | 1/9 | 0 | 1 | 1 | 3.52 |
| c2 | 10/20 (50.00%) | 3/20 (15.00%) | 4/8 | 1/8 | 0 | 2 | 0 | 1.66 |
| c3 | 10/20 (50.00%) | 3/20 (15.00%) | 4/8 | 1/8 | 0 | 2 | 1 | 3.99 |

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
**CNY 0.5785**. Input cache discounts/free credits are ignored; DeepSeek
uses peak rates, and unsuccessful HTTP attempts retain a cost reservation.
Console bills determine the exact charge. Prior connectivity probes are excluded.

Paired gains/losses, complete counts and hashes: `smoke.ablation.json`.
Inspectable before/after cases (local only): `smoke.cases.json`.

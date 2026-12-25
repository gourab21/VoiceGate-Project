# R6: confidence bounds for each tier

Code: `voicegate/eval/rev_r6_bounds.py`.

## What was run

Question: what do the data support for the target false-accept rates of 1% (T2), 0.1% (T3) and 0.01% (T3+)?

**a. Per-trial attack success.** Shown by command tier and by effective tier (the tier after the risk rules), with:
- k, n, the number of owners, and the number of owners with at least one success;
- the bootstrap interval over owners (`eval.metrics.rate_ci`, 1,000 resamples, seed 0);
- exact Clopper-Pearson two-sided 95% intervals and one-sided 95% upper bounds.

Sources, all seed 0:

| Source | How it was obtained |
|---|---|
| E3 VoiceGate | Recomputed with the frozen gate; 0 differences from the released E3 trials |
| AD-0 | CosyVoice2, 10 s sample, reply time drawn like the owner's; recomputed, equal to `timing_stress` (T2 52.1%, T3 20.0%) |
| R1 | Conditions a at 0 s and 0.5 s, and b at 0.5 s |
| R3 | Clones at 0 s, all cloners and CosyVoice2 only |

**b. Single decisions.** The frozen fusion scores the decision rows that the thresholds were set on (dev,
`fit_gate.build_rows` seed 0) and the test rows (seed 1, as in `gate/baselines.py`). This is done separately for cloned,
replayed and genuine audio and for each of the four thresholds. Clones were also scored with the reply time set to 0 s.

**c. Trials needed.** The number of trials needed to show a rate below the target when no attack succeeds.

**d. Design effect.** The design effect from the owner-level variance (ratio estimator), and the effective sample size.

**e. T3+.** What the T3+ data can and cannot show.

## a. Per-trial bounds (seed 0)

| Source | Tier | k/n | Rate | Exact 95% one-sided upper | Owners with a success | Design effect |
|---|---|---|---|---|---|---|
| E3 VoiceGate | command T2 | 91/5,600 | 1.63% | 1.93% | 27/70 | 5.97 |
| E3 VoiceGate | command T3 | 1/5,600 | 0.018% | 0.085% | 1/70 | 1.00 |
| E3 VoiceGate | effective T2 | 91/3,108 | 2.93% | 3.48% | 27/70 | 5.99 |
| E3 VoiceGate | effective T3 | 1/3,726 | 0.027% | 0.127% | 1/70 | |
| E3 VoiceGate | effective T3+ | 0/2,795 | 0 | 0.107% | 0/70 | |
| AD-0 | command T2 | 365/700 | 52.1% | 55.3% | 69/70 | 1.66 |
| AD-0 | command T3 | 140/700 | 20.0% | 22.7% | 50/70 | 2.12 |
| AD-0 | effective T3+ | 52/382 | 13.6% | 16.8% | 30/70 | 1.45 |
| R1 a, replay, 0.5 s | command T2 | 10/700 | 1.43% | 2.41% | 10/70 | 0.88 |
| R1 a, replay, 0.5 s | command T3 | 1/700 | 0.14% | 0.68% | 1/70 | |
| R1 a, replay, 0.5 s | effective T3+ | 0/382 | 0 | 0.78% | 0/70 | |
| R3, clone at 0 s, all | command T2 | 2,353/5,600 | 42.0% | 43.1% | 70/70 | 4.54 |
| R3, clone at 0 s, all | command T3 | 1,281/5,600 | 22.9% | 23.8% | 70/70 | 5.10 |
| R3, clone at 0 s, all | effective T3+ | 701/2,795 | 25.1% | 26.5% | 69/70 | 2.62 |

The full table (all tiers, two-sided intervals, bootstrap intervals, owner-level bounds) is in `table.csv`. Against the
targets:

| Target | Result | Supported by the data? |
|---|---|---|
| E3 T2 below 1% | Rate 1.63% | No. The T2 target is set on dev at 1% and is exceeded on test. |
| E3 T3 below 0.1% | Exact upper bound 0.085% (command tier) | Yes for command tier T3 |
| E3 effective T3 below 0.1% | Exact upper bound 0.127% | Not shown |
| Any T3 target against R3 at 0 s or AD-0 | Rates of 20% to 52% | Far above every target |

## b. Single decisions (frozen fusion, `table_decisions.csv`)

Each threshold was set on the union of all dev attacker rows: 9,600 clone rows and 400 replay rows.

| Split | Audio | t2_pass (1%) | t2 (1%) | t3 (0.1%) | t3p (0.01%) |
|---|---|---|---|---|---|
| Dev | Cloned, n = 9,600 | 87 (0.91%) | 92 (0.96%) | 6 (0.063%) | 0 (upper 0.031%) |
| Dev | Replayed, n = 400 | 13 (3.3%) | 8 (2.0%) | 4 (1.0%) | 1 (0.25%) |
| Test | Cloned, n = 17,600 | 72 (0.41%) | 124 (0.70%) | 9 (0.051%) | 0 (upper 0.017%) |
| Test | Replayed, n = 700 | 4 (0.57%) | 10 (1.4%) | 7 (1.0%) | 4 (0.57%) |
| Dev | Genuine accepted, n = 2,400 | 10.9% | 87.0% | 69.9% | 44.1% |
| Test | Genuine accepted, n = 4,200 | 7.2% | 84.4% | 66.8% | 40.5% |

- **Dev impostor counts above each threshold.** Of 10,000 dev impostor rows: t2_pass 100, t2 100, t3 10 and t3p 1. Each
  is exactly the target share; 10,000 rows is just enough to resolve 0.01% (one row).
- **Replayed audio is accepted far above the targets** at every threshold, on dev and on test. The thresholds are met on
  average only because replay rows are 4% of the dev impostors.
- **Clones replying at 0 s.** With the reply time of the impostor rows set to 0 s, cloned decisions are accepted at
  41% (t2), 29% (t3) and 19% (t3p) on test, and 42%, 30% and 20% on dev.

## c. Trials needed when no attack succeeds

| Target | Rule of three (3/p) | Exact (one-sided 95% upper bound below the target) |
|---|---|---|
| 1% | 300 | 299 |
| 0.1% | 3,000 | 2,995 |
| 0.01% | 30,000 | 29,956 |

These counts assume independent trials. Trials of one owner are not independent (part d), so more are needed.

## d. Design effect and owner-level statements

- **E3 T2.** 91 successes from 27 of 70 owners, design effect 5.97. The effective sample size is about 5,600 / 6.0 ≈ 940,
  not 5,600. Attack successes cluster on a minority of owners.
- **R3 at 0 s:** design effect 4.5 to 5.1. **AD-0:** 1.7 to 2.1. **R1:** about 1, but with too few successes for a stable
  estimate.
- **Too few successes to estimate.** E3 T3 (1 success) and every zero-success cell give no usable design effect. There,
  the per-trial bounds treat correlated trials as independent and are too narrow by an unknown factor.
- **Owner level.** With 0 of 70 owners broken, the exact one-sided 95% upper bound on the share of owners who can be broken
  is 1 - 0.05^(1/70) = 4.19%. For E3 T3, 1 of 70 owners was broken (upper bound 6.6%). For E3 T3+, 0 of 70 owners
  were broken.

## e. T3+

Under E3, the risk rules raised 2,795 attack trials to T3+, spread over all 70 test owners, and none succeeded. The exact
one-sided 95% upper bound is 0.107%. That is ten times the 0.01% target. Showing 0.01% needs about 30,000 independent
attack trials with no success, more with owner clustering, so the T3+ data cannot show that target. On the decision level,
the t3p threshold was set with a single dev impostor row above it, so its dev FAR of 0.01% is resolved by one sample. The
data are consistent with 0.01% for clones that reply at their synthesis time, but they do not demonstrate it. They clearly
reject it for clones that reply at 0 s (25% at T3+) and for replayed audio on the decision level (0.57% on test).

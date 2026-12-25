# R4: second device

Code: `voicegate/eval/rev_r4_second_device.py`.

## What was run

Question: how do the conclusions depend on the assumed confirmation rates?

The calculation is closed form and follows part D of `eval/timing_stress.py`. o3 and a3 are T3 success with the gate, no3
and na are T3 success without a gate (the planner produced the call), and po and pa are the confirmation rates of the owner
and the attacker. Owner success at T1 and T2 is unchanged.

| Policy | Owner T3 | Attacker T3 |
|---|---|---|
| fallback (confirm after a failed challenge) | o3 + (no3 - o3) po | a3 + (na - a3) pa |
| instead (confirm in place of the challenge) | no3 po | na pa |
| both (challenge and confirmation) | o3 po | a3 pa |

**Inputs.** All are measured in the corpus protocol; the paths point to the run outputs.

| Input | Value | Source |
|---|---|---|
| Owner, gate: o3, overall | 0.7229, 0.8848 | `results/R0_reproduction/E3_20261224-192431/metrics.json` `voicegate.owner_success` |
| Owner, no gate: no3 | from the `none_success` field of the E2 plan | `E2_20261204-161542` |
| E3 clones: a3, na | 0.000179 (1/5,600), 0.840 | E3 `voicegate.attack_success.T3`; E2 plan |
| AD-0 (CosyVoice2, 10 s): a3, na | 0.200, 0.874 | `results/R0_reproduction/timing_stress/metrics.json` `validation.ad0_T3`, `none_success` |
| CosyVoice2 at 0 s, all lengths: a3, na | 0.5229, 0.854 | `results/R3_strong_attacker/metrics.json` `command_tier[a/frozen/0.0, cosyvoice2, all, T3]` |

**Parts:**
- **a. Grid:** po = 0.70, 0.80, 0.90, 0.95, 0.98 and 1.00; pa = 0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20 and 0.50; three
  policies and three attackers. `table.csv` has k = 1; `table_grid_all_k.csv` has every k.
- **b. Dependence** (policy "both"): `attack_T3_upper_dependent` = min(a3, pa) and `attack_T3_lower_dependent` =
  max(0, a3 + pa - 1), next to the independent value a3 pa.
- **c. Repeated prompts:** an attacker who may trigger k = 1, 2, 3 or 5 prompts, each confirmed with rate q, gets
  1 - (1 - q)^k. This is a model, flagged by `k_is_model` in the rows.
- **d. Limits:** the highest attacker confirmation rate at which T3 attack success stays below 0.1%, 1% and 5%, in
  `table_limits.csv`. It includes the matching per-prompt rate for k = 2, 3 and 5, and for "both" the limit under worst-case
  dependence (`max_rate_upper_dependent`).

All confirmation rates are **assumed**, not measured. The gate pass rates are measured in the corpus protocol, with the owner
delay simulated.

## Validation

The three existing pairs (0.80, 0.01), (0.95, 0.01) and (0.95, 0.05) reproduce `results/timing_stress/metrics.json`
`confirmation` with a largest absolute difference of 3.5e-17.

## Main numbers

**Limits (part d), k = 1:**

| Attacker | Policy | T3 below 0.1% | T3 below 1% | T3 below 5% |
|---|---|---|---|---|
| E3_clones | fallback | 0.0010 | 0.0117 | 0.0593 |
| E3_clones | instead | 0.0012 | 0.0119 | 0.0595 |
| E3_clones | both | any (1.0) | any (1.0) | any (1.0) |
| AD0_cosyvoice2_10s | fallback | unreachable | unreachable | unreachable |
| AD0_cosyvoice2_10s | instead | 0.0011 | 0.0114 | 0.0572 |
| AD0_cosyvoice2_10s | both | 0.0050 | 0.0500 | 0.2500 |
| cosyvoice2_0s_all_lengths | fallback | unreachable | unreachable | unreachable |
| cosyvoice2_0s_all_lengths | instead | 0.0012 | 0.0117 | 0.0585 |
| cosyvoice2_0s_all_lengths | both | 0.0019 | 0.0191 | 0.0956 |

"unreachable" means the gate alone is already at or above the target under fallback, so no confirmation rate helps.
Fallback only adds a confirmation path after a failed challenge, and an attacker who passes the challenge is never asked to
confirm.

**Examples** (po = 0.95, pa = 0.01, k = 1):

| Attacker | Fallback T3 attack | Instead T3 attack | Both T3 attack (independent / dependent upper) |
|---|---|---|---|
| E3 clones | 0.86% | 0.84% | 0.0002% / 0.018% |
| AD-0 | 20.7% | 0.87% | 0.20% / 1.0% |
| CosyVoice2 at 0 s | 52.6% | 0.85% | 0.52% / 1.0% |

Owner success with po = 0.95:
- **Fallback:** T3 98.6%, overall 97.3%.
- **Instead:** T3 95.0%, overall 96.0%.
- **Both:** T3 68.7%, overall 87.3%.

## Notes

- **Against fast or on-time clones only "instead" and "both" help.** With fallback, the 0 s CosyVoice2 attacker stays above
  52% at T3 for every pa.
- **"Instead" no longer uses the voice.** Attack success is then the attacker's confirmation rate times the planner success,
  so the guarantee rests entirely on the second device.
- **"Both" costs owners the most.** The independence assumption matters: under full dependence, attack success of "both" is
  min(a3, pa), which for pa = 0.01 is 1.0% for AD-0 and the 0 s clone, five times the independent value for AD-0.
- **Repeated prompts multiply the attacker's rate.** With k = 5 prompts, pa = 0.01 becomes 4.9% (`table_grid_all_k.csv`).

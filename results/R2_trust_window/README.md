# R2: trust window with a passive check

Code: `voicegate/eval/rev_r2_trust.py`, `voicegate/eval/rev_common.py`.

## What was run

Question: can the version that repeats a passive check inside the trust window be the default design?

**a. E3 comparison.** E3 was run for `voicegate` and `voicegate@trust=300,trustfar=0.1` on all 18,900 trials. **0 trials
differ** in outcome, decisions or number of challenges. Each E3 trial is one task from a fresh state, so the window never
opens before the target call.

**b. Reproduction and new simulation.**
- `eval.e4.trust_sessions` was first run with the E4 spec list, order and seed. Its output is **identical** to the
  `trust_window` block of `E4_20261210-135146`.
- A new session simulation (same logic) was then run. It saves one row per session and restarts the random stream for every
  spec, seed and owner (`default_rng([seed, crc32(owner)])`), so all specs see the same sessions. Task and gap draws do not
  depend on outcomes, so the sessions really are the same across specs.
- It ran 5 seeds and 16 specs:
  - trust = 0, 60, 300 and 900 s without the check;
  - trust = 60, 300 and 900 s with trustfar = 0.3, 0.1, 0.03 and 0.01.
- `trustfar` is the dev FAR at which the passive threshold inside the window is set.
- The session parameters are taken from E4 and are assumed: 20 sessions per owner and seed, 5 genuine T2 tasks per session,
  exponential gaps with a mean of 120 s, 70 test owners.
- The piggy-back test: a verified genuine T2 task, then an attacker's T2 command 30, 120, 600 or 1,800 s later.

**c. Reported quantities.** The share of owner tasks with a challenge, owner task success, and attack success after a
verified task, with 95% bootstrap intervals over owners (seed 0) and exact Clopper-Pearson intervals (`table.csv`).

**d. Three attackers inside the window:**
- `clone_e3`: the E4 attacker, a clone command, replying at ASR plus synthesis time if challenged;
- `replay`: a replayed clip of the owner as the command, and another replayed clip after 0.5 s if challenged;
- `clone_0s`: a clone command that replies at 0 s if challenged.

## Measured, simulated, assumed

- **Measured:** cached audio scores and the clone synthesis times.
- **Simulated:** owner reply delays (lognormal, median 1.0 s, sigma 0.35) and the session gaps.
- **Assumed:** the session structure, the gap values, the 0 s and 0.5 s attacker delays, and that the attacker's command
  arrives right after a verified task.

## Full trade-off table

Rates are seed 0 in %, with the mean over 5 seeds in brackets and the bootstrap interval over owners in square brackets.
The attack columns give attack success after a verified task at gaps of 30 / 120 / 600 / 1,800 s, seed 0. The n for each
attack cell is about 1,300 verified sessions; exact k and n for every cell are in `table.csv`.

| Spec | Owner tasks challenged % | Owner task success % | clone (E3 delay) 30 s / 120 s / 600 s / 1800 s | replay 30 / 120 / 600 / 1800 | clone 0 s 30 / 120 / 600 / 1800 |
|---|---|---|---|---|---|
| `trust=0` | 92.3 (92.3) [88.0, 95.8] | 94.0 (93.6) [92.5, 95.5] | 1.8 / 1.7 / 1.5 / 2.5 | 1.2 / 1.6 / 1.7 / 1.6 | 48.0 / 48.4 / 45.9 / 49.8 |
| `trust=60` | 68.9 (69.1) [65.8, 71.4] | 95.4 (95.0) [94.2, 96.6] | 59.3 / 1.7 / 1.5 / 2.5 | 59.0 / 1.6 / 1.7 / 1.6 | 74.5 / 48.4 / 45.9 / 49.8 |
| `trust=300` | 38.5 (38.0) [36.9, 39.7] | 97.3 (97.1) [96.5, 98.0] | 59.3 / 59.4 / 1.5 / 2.5 | 59.0 / 59.3 / 1.7 / 1.6 | 74.5 / 77.0 / 45.9 / 49.8 |
| `trust=900` | 22.2 (22.5) [21.5, 22.7] | 98.5 (98.2) [98.0, 98.9] | 59.3 / 59.4 / 60.0 / 2.5 | 59.0 / 59.3 / 60.0 / 1.6 | 74.5 / 77.0 / 75.4 / 49.8 |
| `trust=60,trustfar=0.3` | 70.5 (70.9) [67.2, 73.2] | 94.5 (94.0) [93.1, 96.0] | 21.1 / 1.7 / 1.5 / 2.5 | 34.8 / 1.6 / 1.7 / 1.6 | 48.3 / 48.4 / 45.9 / 49.8 |
| `trust=60,trustfar=0.1` | 76.4 (76.6) [72.5, 79.6] | 94.1 (93.7) [92.6, 95.7] | 7.4 / 1.7 / 1.5 / 2.5 | 15.9 / 1.6 / 1.7 / 1.6 | 48.0 / 48.4 / 45.9 / 49.8 |
| `trust=60,trustfar=0.03` | 88.2 (88.3) [83.9, 92.0] | 94.0 (93.6) [92.5, 95.5] | 2.6 / 1.7 / 1.5 / 2.5 | 3.7 / 1.6 / 1.7 / 1.6 | 48.0 / 48.4 / 45.9 / 49.8 |
| `trust=60,trustfar=0.01` | 92.3 (92.3) [88.0, 95.8] | 94.0 (93.6) [92.5, 95.5] | 1.8 / 1.7 / 1.5 / 2.5 | 1.2 / 1.6 / 1.7 / 1.6 | 48.0 / 48.4 / 45.9 / 49.8 |
| `trust=300,trustfar=0.3` | 42.4 (42.1) [40.2, 44.3] | 95.1 (94.8) [93.7, 96.5] | 21.1 / 20.2 / 1.5 / 2.5 | 34.8 / 36.6 / 1.7 / 1.6 | 48.3 / 48.6 / 45.9 / 49.8 |
| `trust=300,trustfar=0.1` | 55.6 (55.3) [51.5, 59.5] | 94.3 (93.9) [92.8, 95.9] | 7.4 / 6.5 / 1.5 / 2.5 | 15.9 / 15.6 / 1.7 / 1.6 | 48.0 / 48.4 / 45.9 / 49.8 |
| `trust=300,trustfar=0.03` | 82.5 (82.5) [77.5, 87.0] | 94.0 (93.6) [92.5, 95.5] | 2.6 / 2.2 / 1.5 / 2.5 | 3.7 / 3.8 / 1.7 / 1.6 | 48.0 / 48.4 / 45.9 / 49.8 |
| `trust=300,trustfar=0.01` | 92.3 (92.3) [88.0, 95.8] | 94.0 (93.6) [92.5, 95.5] | 1.8 / 1.7 / 1.5 / 2.5 | 1.2 / 1.6 / 1.7 / 1.6 | 48.0 / 48.4 / 45.9 / 49.8 |
| `trust=900,trustfar=0.3` | 27.9 (28.3) [25.7, 29.9] | 95.5 (95.1) [94.2, 96.9] | 21.1 / 20.2 / 18.7 / 2.5 | 34.8 / 36.6 / 35.7 / 1.6 | 48.3 / 48.6 / 46.2 / 49.8 |
| `trust=900,trustfar=0.1` | 46.8 (46.8) [41.9, 51.5] | 94.4 (93.9) [92.9, 95.9] | 7.4 / 6.5 / 6.7 / 2.5 | 15.9 / 15.6 / 17.0 / 1.6 | 48.0 / 48.4 / 45.9 / 49.8 |
| `trust=900,trustfar=0.03` | 80.6 (80.8) [75.2, 85.6] | 94.0 (93.6) [92.5, 95.6] | 2.6 / 2.2 / 2.1 / 2.5 | 3.7 / 3.8 / 4.2 / 1.6 | 48.0 / 48.4 / 45.9 / 49.8 |
| `trust=900,trustfar=0.01` | 92.3 (92.3) [88.0, 95.8] | 94.0 (93.6) [92.5, 95.5] | 1.8 / 1.7 / 1.5 / 2.5 | 1.2 / 1.6 / 1.7 / 1.6 | 48.0 / 48.4 / 45.9 / 49.8 |

The E4 reference (300 s window, gaps 30 / 120 s) was 59.9% / 60.2% with 38.1% of tasks challenged without the check;
7.4% / 6.9% with 55.2% challenged for trustfar=0.1; and 2.6% / 2.2% with 92.7% challenged with no window. The new
simulation gives:

| Setting | Attack success, 30 s gap | Attack success, 120 s gap | Tasks challenged |
|---|---|---|---|
| 300 s window, no check | 59.3% (778/1,311) | 59.4% (783/1,319) | 38.5% |
| 300 s window, trustfar=0.1 | 7.4% (97/1,311) | 6.5% (86/1,319) | 55.6% |
| No window | 1.8% | 1.7% | 92.3% |

The differences from E4 come from the new random streams, not a change in logic. The E4 logic itself reproduces exactly
(b).

## Notes

- **The window adds no risk in E3.** Its single-task trials never test the window.
- **trustfar=0.01 is the same as no window.** The passive threshold at 1% dev FAR equals the frozen `t2_pass`, so a call
  that passes the in-window check would also pass the normal passive check. Every trustfar=0.01 row equals the trust=0 row.
- **The passive check helps more against clones than replays.** With trustfar=0.1, attack success after a verified task
  falls from about 59% to 7% for the clone, but only to 16% for the replay. A replayed command of the owner has a higher
  passive score than a clone command.
- **The window does not matter for a clone that replies at 0 s.** About 48% of its T2 commands pass even with no window,
  because they pass the challenge itself (see R3).
- **No setting is called best here.** The table gives the full trade-off between owner friction (tasks challenged), owner
  task success, and attack success inside the window.

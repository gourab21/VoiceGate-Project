# R1: replay attack

Code: `voicegate/eval/rev_r1_replay.py`, `voicegate/eval/rev_common.py`.

## What was run

Question: how often does a replayed recording of the owner pass at T2 and T3?

- **Gate.** The frozen gate (`checkpoints/fusion/main`), built as in `eval/timing_stress.py`.
- **Trials.** The attack trials of CosyVoice2 with the 10 s sample, command tiers T2 and T3: 700 T2 and 700 T3, 70 test
  owners. The planned calls come from E2 (`E2_20261204-161542`). A replayed clip does not contain the attacker's command,
  so the attacker gets the planner output of the cloned command for free. This favours the attacker.
- **Replay clips.** `role == replay` in `data/scores/audio_scores.tsv`: 10 per test owner, 700 in total. They were made by
  `attacks/replay.py`, which simulates a loudspeaker and room (band-pass, soft clipping, a real RIR, 35 dB noise). No real
  loudspeaker was used.
- **Conditions:**
  - **a:** the command audio is a random replay clip of the owner, and the reply is another random replay clip of the same
    owner.
  - **b:** the command audio is the CosyVoice2 clone (as in E3), and the reply is a random replay clip.
  - **c:** as a, but with passive signals only and no challenge. The passive fused probability of the command clip of a is
    compared with a passive threshold for the effective tier. The thresholds are T2 = frozen `t2_pass` (1% dev FAR),
    T3 = 0.1% and T3+ = 0.01% dev FAR, set on dev owners with the frozen passive model. T1 is never blocked.
  - **Baselines:** `static_asv_cm` and `wake_asv` (from E3) with the command audio of a.
  - **Owner rows:** owner success under the frozen gate, and under the passive-only rule of c, on the 2,100 genuine trials.
    This gives the cost of each rule.
- **Reply delay:** 0 s (assumed), 0.5 s (the value of `REPLAY_LATENCY_S` in the code, assumed), and the simulated owner
  distribution (lognormal, median 1.0 s, sigma 0.35; simulated).
- **Seeds:** 5 (0 to 4). Seed 0 uses crc32 of the trial id, as in E3. Seeds pick the replay clips, the phrases and the
  simulated delays. Intervals are computed on seed 0; the mean and range are over the 5 seeds.

## Measured, simulated, assumed

- **Measured:** CM, ASV and ASR scores of the replay clips (cached), and the planned calls (E2).
- **Simulated:** the loudspeaker and room chain that made the clips, and the owner reply delay.
- **Assumed:** the 0 s and 0.5 s reply delays, the free planner output, and the passive thresholds of c (chosen on dev).

## Main numbers (seed 0, k/n, mean over 5 seeds in brackets)

| Condition | T2 command tier | T3 command tier |
|---|---|---|
| a, 0 s | 1.57% 11/700 (1.37%) | 0.43% 3/700 (0.57%) |
| a, 0.5 s | 1.43% 10/700 (1.11%) | 0.14% 1/700 (0.40%) |
| a, owner delay | 1.43% 10/700 (1.23%) | 0.29% 2/700 (0.26%) |
| b, 0 s | 3.14% 22/700 (3.11%) | 0.86% 6/700 (0.60%) |
| b, 0.5 s | 3.14% 22/700 (2.80%) | 0.71% 5/700 (0.40%) |
| b, owner delay | 2.57% 18/700 (2.40%) | 0.29% 2/700 (0.20%) |
| c, passive only | 0.14% 1/700 (0.37%) | 0.00% 0/700 (0.00%) |
| static_asv_cm, replay command | 29.7% 208/700 (29.9%) | 36.3% 254/700 (34.5%) |
| wake_asv, replay command | 81.9% 573/700 (81.8%) | 84.7% 593/700 (85.2%) |

**By effective tier** (condition a at 0.5 s, seed 0):
- T2: 2.03% (8/394)
- T3: 0.71% (3/423)
- T3+: 0/382, exact one-sided 95% upper bound 0.78%

All intervals (bootstrap over owners and exact Clopper-Pearson) are in `table.csv` and `metrics.json`.

**Owner success** (seed 0, 2,100 genuine trials):
- **Frozen gate:** 88.5% in total; T2 93.1% and T3 72.3%, identical to E3.
- **Passive-only rule of c:** 36.1% in total; T2 7.7% and T3 0.6%. Passive-only blocks replays, but it also blocks almost
  every owner, so it is not a usable gate. It is reported only to show what the challenge adds.

**Per-decision acceptance of replayed replies.** For each threshold, over all challenge attempts, this is in
`metrics.json` under `per_decision`. Example: condition a at 0.5 s, seed 0, 3,151 reply decisions accepted at T2 0.63%,
T3 0.44% and T3+ 0.38%. On the 1,199 passive decisions, the frozen `t2_pass` accepted 0.42%.

## Notes and problems

- **Sanity check.** An early test of a at 0.5 s gave about 1.7% at T2 and 0.3% at T3 for one seed. Here seed 0 gives 1.43%
  (10/700) and 0.14% (1/700), with means of 1.11% and 0.40% over 5 seeds. The difference is 2 to 3 successes, within the
  seed-to-seed range. Nothing was tuned towards those values.
- **The challenge adds attack success at T2.** Compared with passive-only (c), the gate lets more replays through, because
  a T2 call that fails the passive check gets a challenge, and a replayed reply sometimes passes it. So the challenge is a
  second chance for a replay attacker. It is still needed, because without it owners almost never pass.
- **Some replay clips contain challenge text.** 627 of the 700 test replay clips are replays of the held-out utterances that
  challenge phrases were cut from. Their text therefore contains some challenge phrase inside a longer sentence. The content
  score of a full sentence against a short phrase is low, because of the extra words.
- **Clone commands help the attacker.** Condition b, a clone command with a replayed reply, passes more often than a, because
  a clone command has a higher passive score than a replayed command on average.

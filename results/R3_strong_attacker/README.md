# R3: strongest clone attacker

Code: `voicegate/eval/rev_r3_strong.py`, `voicegate/eval/rev_common.py`.

## What was run

Question: how well does the gate hold when the attacker knows the phrase and answers at once?

- **Trials.** All 11,200 attack trials with command tier T2 or T3 (5,600 each), from the E2 plan run, 70 test owners.
  The cloners are F5-TTS (3 and 10 s samples), XTTS-v2 and CosyVoice2 (3, 10 and 30 s samples). F5-TTS has no 30 s sample
  in the released data, so there are 8 cloner by sample-length cells, not 9.
- **a.** The frozen gate (`checkpoints/fusion/main`). The reply is the cached clone of the correct challenge phrase, with a
  fixed delay of 0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0 or 4.0 s.
- **b.** At 0 s, but the clone says a different phrase of the same owner, drawn at random.
- **c.** At 0 s with the correct phrase, for four other gates:
  - `voicegate_-latency` and `voicegate_-content`, the dev refits of E4 (`Factory.fitted`);
  - `any_speed` and `on_time`, the refits of `timing_stress.py`.
  Owner success of each gate is given on the 2,100 genuine trials, with the owner delay simulated.
- **d.** The worst case over delays for each cell: the delay with the highest attack success.
- **Seeds.** 5 seeds (0 to 4), which draw the challenge phrases and the wrong phrases. Seed 0 uses crc32 of the trial id,
  as in E3. Intervals are computed on seed 0; the mean and range are over the 5 seeds.

## Measured, simulated, assumed

- **Measured:** cached ASV, CM and ASR scores of the clones, and the planned calls.
- **Assumed:** the attacker delays (fixed values), and that the attacker has the phrase text in time.
- **Simulated:** owner reply delays (lognormal, median 1.0 s, sigma 0.35).

## Main numbers

Attack success in % by command tier, seed 0, frozen gate, correct phrase (part a). Every cell is 5,600 trials for "All",
1,400 for F5-TTS, and 2,100 for XTTS-v2 and CosyVoice2.

| Delay (s) | All T2 | All T3 | F5 T2 | F5 T3 | XTTS T2 | XTTS T3 | CosyVoice2 T2 | CosyVoice2 T3 |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 42.0 | 22.9 | 39.2 | 8.1 | 16.8 | 3.3 | 69.1 | 52.3 |
| 0.25 | 38.0 | 19.1 | 33.3 | 5.8 | 12.7 | 2.3 | 66.5 | 44.8 |
| 0.5 | 33.4 | 14.7 | 25.8 | 2.9 | 9.4 | 1.2 | 62.5 | 36.0 |
| 0.75 | 28.4 | 10.1 | 19.0 | 1.9 | 6.4 | 0.3 | 56.6 | 25.4 |
| 1.0 | 23.1 | 6.1 | 13.7 | 0.8 | 3.3 | 0.1 | 49.2 | 15.7 |
| 1.5 | 11.7 | 1.6 | 4.1 | 0.1 | 0.9 | 0.0 | 27.6 | 4.1 |
| 2.0 | 2.4 | 0.2 | 0.8 | 0.0 | 0.1 | 0.0 | 5.8 | 0.4 |
| 3.0 | 0.5 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 1.1 | 0.0 |
| 4.0 | 0.5 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 1.1 | 0.0 |

| Gate at 0 s (correct phrase unless noted) | Attack T2 % (k/n) | Attack T3 % (k/n) | Owner success all % | Owner T2 % | Owner T3 % |
|---|---|---|---|---|---|
| a/frozen/0.0 | 42.0 (2353/5600) | 22.9 (1281/5600) | 88.5 | 93.1 | 72.3 |
| b/frozen/wrong_phrase/0.0 | 0.6 (31/5600) | 0.0 (0/5600) | 88.5 | 93.1 | 72.3 |
| c/voicegate_-latency/0.0 | 0.9 (50/5600) | 0.0 (2/5600) | 41.1 | 20.6 | 2.9 |
| c/voicegate_-content/0.0 | 2.8 (155/5600) | 0.0 (2/5600) | 59.6 | 70.7 | 8.1 |
| c/any_speed/0.0 | 0.5 (26/5600) | 0.0 (0/5600) | 51.5 | 49.0 | 5.6 |
| c/on_time/0.0 | 1.1 (62/5600) | 0.0 (2/5600) | 41.1 | 20.6 | 2.9 |

The table for each sample length, the effective tiers (T2, T3, T3+), bootstrap intervals over owners and exact
Clopper-Pearson intervals are in `table.csv` and `table_effective_tier.csv`. The worst case for each cell (part d) is in
`table_worst_case.csv`. For every cell and tier, the worst delay is 0 s. For example, CosyVoice2 with the 10 s sample
reaches 72.0% at T2 (504/700) and 60.1% at T3 (421/700).

## Checks

- **CosyVoice2 at 0 s, T3, all sample lengths:** 52.3% (1,098/2,100). This equals the expected 52.3%.
- **CosyVoice2 at 0 s, T2:** 69.1% (1,452/2,100), against about 69% in the early test.
- **Owner success** of the frozen gate (88.5%), `voicegate_-latency` (41.1%) and `voicegate_-content` (59.6%) equals E4. The
  owner success of `any_speed` (51.5%) and `on_time` (41.1%) equals `results/timing_stress` part C.

## Findings

- **AD-0 is not an upper bound.** AD-0 (CosyVoice2, 10 s sample, reply time drawn like the owner's) passes 20.0% at T3.
  An attacker with the same clone who answers at once passes 60.1% at T3 with the 10 s sample, and 52.3% over all sample
  lengths.
- **Timing carries most of the defence against clones that know the phrase.** Attack success falls steadily with the
  delay, and reaches almost zero at 2 s and above.
- **The content check stops replies with the wrong phrase.** At 0 s, a clone of a different phrase passes 0.6% of T2 and
  0/5,600 T3 (part b). The content check is what forces the attacker to synthesise the right phrase.
- **The other gates stop the 0 s clone only by rejecting owners.** Gates without the latency feature, or refitted with
  attackers of any speed or of the owner's speed, stop the 0 s attacker (at most 2/5,600 at T3). But owners then pass only
  41% to 60% of all tasks, and 3% to 8% of T3 tasks. These gates are not usable as they are.

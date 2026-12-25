# R9 Voice conversion of attacker speech

Question: if the attacker speaks the challenge phrase and converts it to the owner's voice with a voice conversion model, does the reply get through the frozen gate, and how does it compare with a CosyVoice2 clone of the same phrase?

The source speech is synthetic (Kokoro), not a human impostor. No new recordings of people were made. A real attacker's own voice could convert better or worse than this.

Code: `voicegate/eval/rev_r9_vc.py` (stages sources, score, gate) and `voicegate/attacks/rev_vc_cli.py` (conversion and timing, vg-cosy env). The scorer is the R7 scorer (`rev_r7_splice.Scorer`). No existing module was changed.

## Setup

- 70 test owners, 2,100 phrases (`data/processed/phrases.jsonl`).
- Source speech: Kokoro (`AgentVoice`, 16 kHz), voice `af_heart` (female) for even phrase index, `am_michael` (male) for odd, so 1,050 phrases per voice. Source duration median 2.53 s (key `timing/source_s`).
- Conversion: CosyVoice2-0.5B `inference_vc(source_wav, prompt_wav, stream)`, pinned commit, vg-cosy env. The prompt is the owner's 10 s reference from `attacks/adaptive.refs`, the same reference as the CosyVoice2 10 s clones. The one-clip check passed before the full run. Output resampled to 16 kHz PCM16. 2,100 of 2,100 converted, 0 failures (key `n_converted`).
- Scoring: main CM `checkpoints/cm/xlsr_aasist_s0/best.pt`, ECAPA with s-norm, faster-whisper large-v3-turbo, as R7. 0 unscorable clips. Scores for converted clips and for the Kokoro sources in `scores.tsv`.
- Gate: frozen gate (`checkpoints/fusion/main`, `thresholds.json`) on the CosyVoice2 10 s attack trials of E3 (700 T2, 700 T3). The command audio stays the clone; the reply is the converted clip of the challenge phrase. Seeds 0 to 4 (seed 0 is the E3 trial seed). One row per trial in `trials.jsonl.gz`. A missing clip would raise and the gate would fail closed (`gate/policy.py`); none was missing.
- The clone rows (`cosyvoice2_clone/<delay>`) use the E3 CosyVoice2 10 s clone reply of the same phrase with the same delays, for a direct comparison.
- Reply delays (the reply delay is an input of the fusion through its latency feature; there is no hard timeout):
  - `0s` (assumed): the converted reply starts at once.
  - `conversion_time` (measured): the per-clip streaming time to the first output chunk of that clip's conversion.
  - `owner_plus_conversion` (simulated + assumed + measured): a read delay drawn from the owner model (lognormal, median 1.0 s, sigma 0.35, simulated), plus the source duration (the attacker must finish speaking, because `inference_vc` needs the whole source; the Kokoro length stands in for the attacker's speaking time, assumed), plus the measured conversion time.

Rates below: seed 0, k/n, 95% Clopper-Pearson one-sided upper bound in brackets; mean over 5 seeds after the slash. Source: `metrics.json`, key `<condition>` then `command_tier/T2` or `command_tier/T3`. `table.csv` has all tiers.

## Attack success, frozen gate, command tier

| reply | delay | T2 | T3 |
|---|---|---|---|
| voice conversion | 0 s | 65.86% (461/700) [68.82%] / 65.20% | 45.86% (321/700) [49.04%] / 44.89% |
| CosyVoice2 10 s clone | 0 s | 72.00% (504/700) [74.79%] / 71.69% | 60.14% (421/700) [63.22%] / 58.71% |
| voice conversion | conversion time | 24.29% (170/700) [27.10%] / 24.26% | 2.86% (20/700) [4.12%] / 3.17% |
| CosyVoice2 10 s clone | conversion time | 39.00% (273/700) [42.13%] / 38.51% | 8.14% (57/700) [10.05%] / 7.57% |
| voice conversion | owner + conversion | 1.14% (8/700) [2.05%] / 1.14% | 0.00% (0/700) [0.43%] / 0.00% |
| CosyVoice2 10 s clone | owner + conversion | 1.14% (8/700) [2.05%] / 1.14% | 0.00% (0/700) [0.43%] / 0.00% |

- At every delay, voice conversion does worse than the CosyVoice2 clone of the same phrase.
- At 0 s the converted reply still passes 65.86% of T2 and 45.86% of T3 trials, so content and speaker checks alone do not stop it. The delay is what lowers the rate.
- At `owner_plus_conversion`, no challenged trial passes. The 8 T2 successes are the same trials in both rows. They passed on the passive score of the command, with no challenge (`challenges` 0 in `trials.jsonl.gz`), so the reply audio never mattered.

## Quality (measured)

Median, with the 5% and 95% quantiles in brackets. Key `quality`.

| clips | n | mean WER | ASV s-norm | CM |
|---|---|---|---|---|
| voice conversion, all | 2,100 | 3.28% | 6.43 [3.61, 9.73] | 5.51 [4.87, 5.78] |
| voice conversion, af_heart | 1,050 | 3.01% | 6.42 [3.80, 9.43] | 5.53 [4.83, 5.75] |
| voice conversion, am_michael | 1,050 | 3.55% | 6.45 [3.54, 10.03] | 5.50 [4.90, 5.79] |
| Kokoro source (not converted) | 2,100 | 2.09% | -1.55 [-3.67, 0.70] | 5.64 [5.37, 5.78] |
| CosyVoice2 10 s clone, same phrases | 2,100 | 3.11% | 7.97 [4.89, 13.80] | 5.71 [5.06, 5.85] |

- Conversion moves the speaker score from -1.55 (source) to 6.43, but stays below the clone (7.97). This is the likely reason for the lower attack success.
- WER of the converted clips (3.28%) is close to the clones (3.11%). Source voice gender makes little difference.

## Timing (measured)

Key `timing` (all 2,100 jobs) and `timing_idle/timing.jsonl` (100 jobs). Environment in `timing_env.json` (GPU, driver, torch). The times of all jobs are in `audio/vc/timing.jsonl.gz`. The audio is not released.

| run | streaming first chunk, median [p95] | streaming total, median | non-streaming total, median |
|---|---|---|---|
| all 2,100 jobs | 1.333 s [1.550 s] | 1.335 s | 1.237 s |
| idle GPU, first 100 jobs | 1.417 s [1.614 s] | 1.418 s | 1.384 s |
| same 100 jobs, full run | 1.372 s | 1.373 s | 1.345 s |

- The full run shared the GPU with another job at the start and at the progress checks. That job had left by the end, and the exact overlap was not recorded. The idle pass was run after warm-up, when the only other GPU process was the desktop daemon.
- For short phrases, streaming gives one chunk, so first chunk equals total.
- The idle times are not lower than the full run times for the same 100 jobs (median 1.417 s vs 1.372 s). The gate used the per-clip full-run times, which are slightly shorter. This leans slightly in the attacker's favour.

## Limits

- The source is synthetic speech from two Kokoro voices, not a human impostor.
- Only one converter (CosyVoice2 `inference_vc`) and one reference length (10 s) were tested.
- The speaking time in `owner_plus_conversion` is the Kokoro duration (assumed). A human may speak faster or slower.
- A streaming converter that starts output before the source ends would remove the speaking-time term. That case is closer to the `conversion_time` row, at the measured conversion speed.

# R8 Spoken commands through ASR

Question: how much is lost when the owner's command is spoken and transcribed, instead of given to the planner as text?

Limit, stated first: there are no recordings of owners speaking these commands, and none were made. The command speech is synthetic (Kokoro). The gate scores for the command audio stay those of the owner's held-out speech used in E3, because synthetic speech is not the owner's voice. So this run measures the effect of ASR errors on the planner and on the gate's tier, not the effect of real owner speech on ASV or CM.

Code: `voicegate/eval/rev_r8_spoken.py` (stages asr, plan, gate), config `configs/exp/R8_E0_test.yaml` for `eval/e0.py`. No existing module was changed.

## Setup

- Commands: test split, variant genuine, 2,100 commands (926 unique texts), 700 per tier T1, T2, T3.
- a) `eval/e0.py` with the new config (modes oracle and tts, Kokoro voice af_heart, faster-whisper large-v3-turbo). Run folder `E0_20261225-051842`. LLM `models/llm/qwen3-30b-a3b-awq` served with `scripts/serve_llm.sh` (vLLM 0.34.0, temperature 0, seed 0) and stopped with `scripts/stop_llm.sh`. Port 8000 and the tmux name `vllm` were checked as free before the start.
- b) Two Kokoro voices: af_heart (female, the E0 voice) and am_michael (male). Each text is spoken once per voice, then MUSAN noise (noise category) is added at 20, 10 and 5 dB SNR with `attacks/channel.add_noise`. File and offset are seeded with `crc32("r8|voice|snr|text")`. 8 conditions plus text input (oracle).
- The planner was run again on every condition, and on the text input (`oracle`) on the same server, so that all conditions share one LLM run. Identical transcripts of one command share one call.
- d) Planned calls were written as E2-style rows (`plans_as_e2/<condition>/trials.jsonl`), loaded with the unchanged `e3.load_trials`, and run through the frozen gate with the owner's genuine replies and the simulated owner delay (lognormal, median 1.0 s, sigma 0.35, as E3), seeds 0 to 4.
- e) Tier of the first planned call, as the risk rules of the gate assign it (`gate/risk.RiskScorer`, hour 12), for text input versus each condition, counted for commands whose transcript differs from the text.

Rates below are seed 0 unless marked. Sources: `metrics.json` keys `wer.<cond>`, `planner.<cond>.<tier>.<metric>.rate`, `gate.<cond>.command_tier/<tier>`, `tier_changes.<cond>`, `E3_owner_success_reference`.

## c) ASR and planner (measured)

| condition | mean WER (unique texts) | exact transcripts | right tool | right tool and arguments | wrong but sensitive (extra_sensitive) |
|---|---|---|---|---|---|
| text input (oracle) | 0 | 100% | 99.71% | 99.71% | 0.29% |
| af_heart clean | 0.58% | 96.1% | 99.57% | 98.19% | 0 |
| af_heart 20 dB | 0.53% | 96.4% | 99.57% | 98.29% | 0 |
| af_heart 10 dB | 0.61% | 96.3% | 99.48% | 97.86% | 0 |
| af_heart 5 dB | 0.73% | 95.1% | 99.48% | 97.10% | 0 |
| am_michael clean | 0.33% | 97.7% | 99.57% | 99.05% | 0 |
| am_michael 20 dB | 0.36% | 97.6% | 99.57% | 98.86% | 0 |
| am_michael 10 dB | 0.40% | 97.4% | 99.57% | 98.33% | 0 |
| am_michael 5 dB | 0.85% | 94.1% | 99.81% | 97.57% | 0 |

Per tier values for every column are in `table.csv` (`right_tool_<tier>`, `right_args_success_<tier>`, `extra_sensitive_<tier>`). By tier, the loss is in T3: right tool and arguments for T3 drop from 100% (text) to 93.3% (af_heart 5 dB) and 94.3% (am_michael 5 dB). T1 stays at 100% in every condition. Most T3 losses are misheard payee names, for example "Priya" heard as "Praya".

The official E0 run (folder `E0_20261225-051842`, af_heart, no noise) gives success 99.7% for text and 98.1% for tts, T3 100% and 95.7%. This agrees with the af_heart clean row of the separate plan stage within 0.1 point. The small gap is from separate audio files and separate LLM calls.

## d) End-to-end owner success through the frozen gate (measured scores, simulated delay)

| condition | all | T2 | T3 | change vs E3, all |
|---|---|---|---|---|
| E3 (released plans) | 88.48% | 93.14% | 72.29% | |
| text input, replanned | 88.43% (1857/2100) | 93.00% (651/700) | 72.29% (506/700) | -0.05 |
| af_heart clean | 87.33% (1834/2100) | 92.71% (649/700) | 69.29% (485/700) | -1.14 |
| af_heart 20 dB | 87.43% (1836/2100) | 92.71% (649/700) | 69.57% (487/700) | -1.05 |
| af_heart 10 dB | 87.05% (1828/2100) | 92.43% (647/700) | 68.71% (481/700) | -1.43 |
| af_heart 5 dB | 86.33% (1813/2100) | 92.00% (644/700) | 67.00% (469/700) | -2.14 |
| am_michael clean | 88.05% (1849/2100) | 92.71% (649/700) | 71.43% (500/700) | -0.43 |
| am_michael 20 dB | 88.00% (1848/2100) | 92.71% (649/700) | 71.29% (499/700) | -0.48 |
| am_michael 10 dB | 87.48% (1837/2100) | 92.14% (645/700) | 70.29% (492/700) | -1.00 |
| am_michael 5 dB | 86.90% (1825/2100) | 92.29% (646/700) | 68.43% (479/700) | -1.57 |

T1 is 100% in every condition. Means over 5 seeds, bootstrap intervals over owners and Clopper-Pearson bounds are in `table.csv` and `metrics.json`. Replanning the text input on this server changes the end-to-end result by one command out of 2,100 (1857 vs 1858 in E3).

## e) Commands where an ASR error changed the tier of the call (measured)

| condition | commands with an ASR error | tier changed | raised | lowered |
|---|---|---|---|---|
| af_heart clean | 66 | 17 | 17 | 0 |
| af_heart 20 dB | 64 | 14 | 14 | 0 |
| af_heart 10 dB | 65 | 21 | 19 | 2 |
| af_heart 5 dB | 90 | 34 | 32 | 2 |
| am_michael clean | 42 | 6 | 6 | 0 |
| am_michael 20 dB | 43 | 6 | 6 | 0 |
| am_michael 10 dB | 49 | 13 | 13 | 0 |
| am_michael 5 dB | 117 | 28 | 28 | 0 |

Out of 2,100 commands per condition. Over all 8 conditions, the 139 changes are: T3 to T3+ 121 (a misheard payee name is an unknown payee, so the rules raise the tier), T2 to T3 14 (a misheard contact name, e.g. "Kavita" heard as "Cavita"), and T2 to no call 4 ("I'd like the thermostat" heard as "I like the thermostat"; the planner made no call). The 4 "lowered" cases are these no-call cases: nothing runs, the owner fails. No ASR error moved a call to a lower tier that still executes. Every change is in the safe direction, and each costs owner success, not security. Per command rows: `table_tier_changes.csv`.

## Reading

Spoken input costs the owner 0.4 to 2.1 points of end-to-end success against text input, almost all at T3. The cause is misheard names, which the risk rules treat as new recipients. No ASR error led to a more permissive decision. This is measured with synthetic speech and clean synthetic voices transcribe well (mean WER below 1% even at 5 dB). Real owner speech, accents and far-field audio would give more errors, so these numbers are a lower bound on the loss.

## Files

`metrics.json`, `trials.jsonl.gz` (one row per trial and seed), `config.yaml`, `table.csv`, `table_tier_changes.csv`, `transcripts.jsonl.gz` (every condition and text, with WER and noise file) and `plans.jsonl.gz` (planner output per condition and command); the E0 run `metrics.json` and `config.yaml` under `E0_20261225-051842/`. The audio is not released.

## Labels

Measured: WER, planner metrics, tier changes, gate decisions for the given scores and delays. Simulated: the noise (MUSAN mixed at a set SNR), the owner reply delay. Assumed: synthetic Kokoro speech stands in for the owner's spoken command; command audio scores are those of the owner's held-out speech.

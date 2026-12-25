# R0: reproduction check

Code: `voicegate/eval/rev_r0_timing.py`, `voicegate/eval/rev_r0_compare.py`.

## What was run

All runs used the current repository (`VoiceGate-Project`, commit 78623c1). `voicegate.__file__` pointed inside the working
copy before each run.

- **Unit tests:** `pytest tests -q`, 53 passed.
- **E3 and E4:** `scripts/run.py` with the released configs. The override `paths.results=results/R0_reproduction` puts the run
  folders and their registry line in this folder, so `results/REGISTRY.csv` was not touched. The two run folders are
  `E3_20261224-192431` and `E4_20261224-192442`.
- **timing_stress:** `eval/timing_stress.py` run unchanged through a wrapper that redirects its single output file to
  `timing_stress/metrics.json` here.
- **Comparison:** every trial row of every gate, and every key of `metrics.json`, compared with `E3_20261210-132521`,
  `E4_20261210-135146` and `results/timing_stress/metrics.json`.

## Result

| Check | Result |
|---|---|
| E3 trial rows that differ (113,400 rows, 6 gates) | 0 |
| E3 `voicegate` rows that differ (18,900) | 0 |
| E4 trial rows that differ (302,400 rows) | 0 |
| E3 and E4 `metrics.json` keys that differ | 0 and 0 |
| `timing_stress` `metrics.json` keys that differ | 0 |

The values expected from the paper all reproduce:

| Quantity | Value |
|---|---|
| VoiceGate attack success, T2 | 1.6% (91/5,600) |
| VoiceGate attack success, T3 | 0.02% (1/5,600) |
| Owner success, all / T2 / T3 | 88.5% / 93.1% / 72.3% |
| Challenges per task | 0.94 |
| Clone replying at 0 s, T3, all cloners | 22.9% (F5-TTS 8.1%, XTTS-v2 3.3%, CosyVoice2 52.3%) |
| AD-0, T2 / T3 | 52.1% / 20.0% |

Owner success is 88.5%, not 98.8%, so the clone synthesis times (`data/vgclone/<cloner>/results.jsonl`) were found and used.

All values are measured in the sense of the paper: cached scores plus the simulated owner delay of E3.

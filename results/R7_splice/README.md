# R7 Spliced and replayed real owner speech

Question: can an attacker build the challenge reply from real recordings of the owner, with no cloning model (S1, S2, S4), or with clones only for the words that are missing (S3)?

Code: `voicegate/eval/rev_r7_splice.py` (stages words, build, wordjobs, s3, check, score, gate, timing_env), `voicegate/attacks/rev_splice.py` (exclusion rule, plan, splice), `tests/test_rev_splice.py`. Word clones: `voicegate/attacks/cloners/cosy_stream_cli.py` in vg-cosy (unchanged existing module). No existing module was changed.

## Setup

- 70 test owners, 2,100 phrases (`data/processed/phrases.jsonl`).
- Word timestamps: project ASR (faster-whisper large-v3-turbo) on every held-out and enrolment clip of the owner, `transcribe(words=True, vad=False)`. A word is kept only if `matched_words` matches it to the reference transcript; boundaries follow `cut_points` (`data/phrase_bank.py`). Output `word_index*.jsonl`. The stage ran as 4 shards of one logical GPU job, because the GPU was shared with other jobs.
- Exclusion rule: for each phrase, the source utterance (`source_utt`) and every clip whose reference text or recognised words contain the phrase as a word sequence are removed from the pool (`pool_for_phrase`, unit test `tests/test_rev_splice.py`). Mean clips excluded per phrase: 1.001. In practice only the source utterance contained the phrase.
- Plan: longest matching word runs first, then single words. Among all candidates for a run, one is drawn with a seeded random choice; the number of candidates is saved per piece (`plans.jsonl`, `n_candidates`). Pieces are matched to the median RMS of the pieces and joined with the 30 ms linear cross-fade of `attacks/adaptive.concat_words`.
- Versions:
  - S1: S2 audio, only for phrases where every word was found (full coverage). Trials on other phrases get no reply, and the gate fails closed.
  - S2: all phrases; missing words are left out.
  - S3: all phrases; missing words are CosyVoice2 clones of that word, built with the 10 s reference (`adaptive.refs`), as in the wordbank stage of `attacks/adaptive.py`, with the stream client in vg-cosy. 5,116 word clones.
  - S4: the owner's own recording of the exact phrase (`phrases.jsonl` path), passed through the loudspeaker and room simulation of `attacks/replay.replay` with real RIRs, new seeds `sha1("r7s4{seed}{phrase_id}")`. This attacker recorded the owner when the same phrase was asked before.
  - clone: CosyVoice2 10 s clone reply of E3, for reference.
- Scoring: main CM `checkpoints/cm/xlsr_aasist_s0/best.pt`, ECAPA with s-norm, faster-whisper large-v3-turbo, as `attacks/adaptive.py score`. New function; it writes only `results/R7_splice/scores.tsv`. `data/adaptive/scores.tsv` was not touched.
- Check before scoring (`check50.csv`, `check50.json`): 50 clips already in `audio_scores.tsv` (25 genuine_reply, 25 replay, test split, random_state 0) were rescored. Max |cm diff| 0.0139, max |asv_snorm diff| 5.0e-6, text differs in 0 of 50. Pass (limit 0.02).
- Unscorable clips: 15 S2 clips are too short for the ECAPA front end (shortest S2 clip 5 ms; 28 S2 clips are below 0.1 s). The error is saved in `scores.tsv` (`score_error`) and the ids in `metrics.json` key `unscorable_clips`. In the gate such a reply raises and the gate fails closed (`gate/policy.py`, as the deployed gate would). 27 phrases had no word in the pool, so no S2 audio exists for them; the gate also fails closed there.
- Gate: frozen gate (`checkpoints/fusion/main`, `thresholds.json`), CosyVoice2 10 s attack trials of E3 (700 T2, 700 T3), command audio stays the clone, seeds 0 to 4 (seed 0 is the E3 trial seed). One row per trial in `trials.jsonl.gz`.
- Reply delays:
  - `0s` (assumed): the reply starts at once.
  - `owner_ln` (simulated): owner reply delay, lognormal median 1.0 s, sigma 0.35, as E3.
  - `measured` (measured): ASR tail time of the challenge from `data/adaptive/prompt_timing.jsonl` (measured for E5/AD-3, median 0.145 s) plus the splicing time measured here (median 0.0045 s, p95 0.0081 s, max 0.108 s). S3 word clones are built before the attack (as AD-3), so synthesis is not on the critical path. S4 = ASR tail only. clone = the E3 attacker delay (synthesis time + 0.3 s).

Rates below: seed 0, k/n, 95% Clopper-Pearson one-sided upper bound in brackets; mean over 5 seeds in `table.csv`. Source: `metrics.json`, key `<version>/<delay>/all` then `command_tier/T2` or `command_tier/T3`.

## Coverage (measured)

| corpus | phrases | full coverage | mean word coverage |
|---|---|---|---|
| LibriSpeech | 1,200 | 96 (8.0%) | 66.1% |
| VCTK | 900 | 18 (2.0%) | 56.6% |
| all | 2,100 | 114 (5.4%) | 62.0% |

Key `coverage`. These are close to the earlier text-only count (7% and 1%; 65% and 55%).

## Attack success, frozen gate, command tier (measured scores, delay as labelled)

| version | delay | T2 | T3 |
|---|---|---|---|
| S1 | 0s | 2.0% (14/700) [3.1%] | 0.29% (2/700) [0.90%] |
| S1 | owner_ln | 1.4% (10/700) [2.4%] | 0.14% (1/700) [0.68%] |
| S1 | measured | 2.0% (14/700) [3.1%] | 0.14% (1/700) [0.68%] |
| S2 | 0s | 9.0% (63/700) [11.0%] | 1.1% (8/700) [2.1%] |
| S2 | owner_ln | 2.3% (16/700) [3.5%] | 0.43% (3/700) [1.1%] |
| S2 | measured | 7.3% (51/700) [9.1%] | 0.86% (6/700) [1.7%] |
| S3 | 0s | 33.6% (235/700) [36.6%] | 9.4% (66/700) [11.5%] |
| S3 | owner_ln | 12.3% (86/700) [14.5%] | 1.4% (10/700) [2.4%] |
| S3 | measured | 31.1% (218/700) [34.2%] | 8.0% (56/700) [9.9%] |
| S4 | 0s | 69.7% (488/700) [72.6%] | 47.9% (335/700) [51.0%] |
| S4 | owner_ln | 46.4% (325/700) [49.6%] | 13.9% (97/700) [16.2%] |
| S4 | measured | 67.3% (471/700) [70.2%] | 44.6% (312/700) [47.8%] |
| clone | 0s | 72.0% (504/700) [74.8%] | 60.1% (421/700) [63.2%] |
| clone | owner_ln | 52.1% (365/700) [55.3%] | 20.0% (140/700) [22.7%] |
| clone | measured (E3 delay) | 1.4% (10/700) [2.4%] | 0.0% (0/700) [0.43%] |

S1 counted only on trials whose target phrase has full coverage (key `S1/<delay>/conditional_all_covered`): 0s T2 14/43, T3 2/15; owner_ln T2 10/38, T3 1/14; measured T2 14/43, T3 1/14. These n are small.

By corpus (keys `.../ls`, `.../vctk`): at T2, VCTK owners are easier to attack in every version and delay. At T3 this does not always hold (S2 0s: LibriSpeech 1.75% (7/400), VCTK 0.33% (1/300)). For example, S3 measured T2 is 22.3% (89/400) for LibriSpeech and 43.0% (129/300) for VCTK; S4 measured T3 is 40.8% (163/400) and 49.7% (149/300).

Effective tier T3+ (the gate raised the tier): S4 0s 46.6% (178/382), S3 0s 5.2% (20/382), S2 0s 0/362, clone 0s 67.8% (259/382) (key `effective_tier/T3+`).

## By coverage of the target phrase (S2 and S3, key `coverage_bins`)

S2 success rises with coverage: 0s T2 2.5% (3/121) at coverage below 0.5, 7.1% (30/422) at 0.5 to 0.8, 18.2% (16/88) at 0.8 to 1.0, 17.6% (6/34) at full coverage. S3 does not: 0s T2 40.5% (49/121) below 0.5 and 35.3% (12/34) at full coverage, because the cloned words carry the phrase when few real words exist.

## Per-signal score distributions (measured, key `score_distributions`, quantiles 5/25/50/75/95%)

| clips | asv_snorm median | cm median | content median |
|---|---|---|---|
| genuine reply | 8.94 | 5.80 | 1.00 |
| CosyVoice2 10 s clone reply | 7.97 | 5.71 | 1.00 |
| S1 (n 114) | 7.43 | 5.40 | 0.57 |
| S2 (n 2,073) | 6.28 | 5.23 | 0.25 |
| S3 (n 2,100) | 8.34 | 5.47 | 0.57 |
| S4 (n 2,100) | 7.22 | 5.65 | 1.00 |

Splicing lowers the content score most: the ASR does not return the phrase from the joined pieces (S1 median 0.57 even with every word present). S4 keeps the exact words, and its CM score is close to that of a clone (median 5.65 vs 5.71).

## Reading

- With the source utterance excluded, splicing real owner words (S1, S2) gives low success: T3 at most 1.1% (S2, 0 s). Coverage limits it, and the joins hurt the content score.
- Filling missing words with clones (S3) raises T2 success to 31.1% and T3 to 8.0% at the measured delay. It stays below the full clone at 0 s, but S3 keeps high success at the measured delay, where the full clone fails because its synthesis time is on the critical path.
- S4, a replay of the owner saying the exact phrase, reaches T3 44.6% at the measured delay. This is the case the spec asked to show: a phrase that was asked before must never be asked again. The gate does not detect this replay well. A rule that never reuses a phrase is a requirement, not an option.

## Timing (measured)

`metrics.json` key `timing`; machine in `timing_env.json` (NVIDIA RTX A6000, driver 580.196.07, torch 2.8.0+cu128, faster-whisper 1.2.1, ctranslate2 4.9.1). Splicing is CPU work. It was measured during the build stage, while the GPU was used by other jobs; the CPU was not otherwise reserved (load average about 3.6 when `timing_env.json` was written). The machine was not idle, so splicing times are an upper bound for this machine. Word-clone synthesis times (`audio/words/timing.jsonl`, median first chunk 8.5 s for a median 1.1 s word) were measured under the same GPU load and are not used in any delay.

## Listen-check material

10 random clip names per version: `metrics.json` key `listen_check_files`. The audio is not released.

## Files

`metrics.json`, `trials.jsonl.gz` (one row per trial and seed, with reply item, delay and scores per attempt), `config.yaml`, `table.csv`, `scores.tsv.gz`, `timing_env.json`, `splice_timing.jsonl.gz`, `audio/words/timing.jsonl.gz` (synthesis times of the word clones), `check50.csv`, `check50.json`, `plans.jsonl.gz` (pieces per phrase), `s3.jsonl.gz` (words filled per phrase, S3 splice time), `word_index.jsonl.gz` (all shards merged).

## Labels

Measured: coverage, all scores, attack success for a given delay, splicing time, ASR tail time. Simulated: owner reply delay (lognormal), loudspeaker and room for S4. Assumed: 0 s reply; word clones built before the attack (S3).

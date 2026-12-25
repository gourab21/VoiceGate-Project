# Reproducing VoiceGate

All paths are relative to the release root, called `PROJECT_ROOT` below. The code expects this layout:

```
PROJECT_ROOT/
├── voicegate/      code, configs, scripts, tests, lockfiles
├── models/         downloaded model weights          (Section 1)
├── data/raw/       downloaded datasets               (Section 2)
├── data/processed/ manifests (released) and owner clips (rebuilt)
├── data/vgclone/   clip lists and synthesis times (released), clone audio (rebuilt, Section 5, step 6)
├── data/adaptive/  scores and reply times of the adaptive attacker (released), audio (rebuilt, Section 5, step 12)
├── data/scores/    cached scores (released)
├── checkpoints/    fusion and thresholds (released), CM checkpoints (rebuilt)
├── results/        run folders (released)
├── envs/  miniforge3/  cache/  logs/  tmp/   created locally
```

Every shell starts with:

```bash
source voicegate/scripts/vg_env.sh      # sets PROJECT_ROOT and keeps all caches and temp files inside it
vg_activate vg-main
cd $PROJECT_ROOT/voicegate
```

Long jobs are meant to run in `tmux` with logs in `$PROJECT_ROOT/logs/`. Every script is resumable: re-running the same
command skips finished outputs.

## 0. Setup

```bash
# Miniforge inside the project (no conda init)
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p "$PROJECT_ROOT/miniforge3"
source voicegate/scripts/vg_env.sh

bash voicegate/scripts/setup_envs.sh vg-main vg-vllm vg-f5 vg-xtts vg-cosy
bash voicegate/scripts/make_env_ho.sh             # only for the held-out cloner (E7)
bash voicegate/scripts/get_third_party.sh         # AASIST, ASVspoof 5 scorer, CosyVoice at pinned commits
```

`setup_envs.sh` installs current releases of the listed packages. To get the exact versions used for the paper, install
from the lockfiles instead: `conda env create -p envs/<env> -f voicegate/envs/<env>.yml` or
`pip install -r voicegate/envs/<env>.txt`.

| Env | Python | Key packages | Used for |
|---|---|---|---|
| `vg-main` | 3.11 | torch 2.8.0 (CUDA 12.8), transformers, speechbrain, faster-whisper, kokoro, scikit-learn | agent, gate, CM training, evaluation, figures |
| `vg-vllm` | 3.11 | vllm 0.34.0 | serving the agent LLM |
| `vg-f5` | 3.11 | f5-tts | F5-TTS clones |
| `vg-xtts` | 3.11 | coqui-tts | XTTS-v2 clones |
| `vg-cosy` | 3.10 | CosyVoice requirements (commit in `envs/vg-cosy.commit`) | CosyVoice2 clones, streaming adaptive attacker |
| `vg-ho` | 3.11 | chatterbox | held-out cloner (E7) |

## 1. Models

All models are open-weight and run locally. No model is gated.

```bash
mkdir -p $PROJECT_ROOT/models && cp models_lock/MODEL_LOCK.json $PROJECT_ROOT/models/
python scripts/download_models.py                 # main set, about 27 GB
bash scripts/dl_e7.sh                             # transfer models for E7
```

| Lock name | Repository | Licence | Used for |
|---|---|---|---|
| `llm_main` | `stelterlab/Qwen3-30B-A3B-Instruct-2507-AWQ` | Apache-2.0 | agent planner |
| `asr` | `deepdml/faster-whisper-large-v3-turbo-ct2` | MIT | speech recognition, content score |
| `ecapa` | `speechbrain/spkrec-ecapa-voxceleb` | Apache-2.0 | speaker verification |
| `wavlm_sv` | `microsoft/wavlm-base-plus-sv` | MIT | ASV transfer (E7) |
| `xlsr` | `facebook/wav2vec2-xls-r-300m` | Apache-2.0 | CM front end |
| `aasist` | github.com/clovaai/aasist | MIT | AASIST baseline |
| `f5` | `SWivid/F5-TTS` (F5TTS_v1_Base) | CC-BY-NC-4.0 (weights) | cloner |
| `vocos` | `charactr/vocos-mel-24khz` | MIT | F5-TTS vocoder |
| `xtts` | `coqui/XTTS-v2` | CPML (non-commercial) | cloner |
| `cosyvoice2` | `FunAudioLLM/CosyVoice2-0.5B` | Apache-2.0 | cloner, adaptive attacker |
| `kokoro` | `hexgrad/Kokoro-82M` | Apache-2.0 | agent voice for challenges |
| `llm_32b` | `Qwen/Qwen3-32B-AWQ` | Apache-2.0 | LLM transfer (E7) |
| `llm_7b` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | Apache-2.0 | LLM transfer (E7) |
| `heldout` | `ResembleAI/chatterbox` | MIT | held-out cloner (E7) |

Full revision hashes are in `voicegate/models_lock/MODEL_LOCK.json`.

## 2. Datasets

```bash
bash scripts/download_data.sh                     # LibriSpeech, VCTK, MUSAN, RIRs
bash scripts/download_asvspoof5.sh                # ASVspoof 5 (about 134 GB)
python scripts/prepare_manifests.py librispeech musan rirs vctk asvspoof5
```

| Dataset | Source | Licence | Used for |
|---|---|---|---|
| ASVspoof 5 | Zenodo record 14498691 | ODC-By | CM training and evaluation |
| LibriSpeech dev-clean, test-clean, train-clean-100 | OpenSLR SLR12 | CC BY 4.0 | owners, phrase bank, s-norm cohort |
| VCTK 0.92 | Edinburgh DataShare | CC BY 4.0 | owners |
| MUSAN | OpenSLR SLR17 | CC BY 4.0 | CM augmentation, noise channel |
| RIRs and noises | OpenSLR SLR28 | Apache-2.0 | CM augmentation, reverberation and replay |

Keep about 200 GB free before downloading everything.

## 3. Hardware and run time

One NVIDIA RTX A6000 (48 GB), 128 GB RAM, Ubuntu 24.04. LLMs are 4-bit AWQ.
Approximate times: CM training (seven runs) 2 to 3 days; clone generation (52,800 clips) about 1 day; E2 plans about
6 h; E3 and E4 minutes (cached scores); E5 a few hours. E5 measures timing, so run it on an otherwise idle GPU.
Do not train CMs while the LLM server is running.

## 4. What the released files allow without a GPU

With `results/`, `data/scores/` and `checkpoints/` (decompress `*.gz` first) you can regenerate every table and figure
and check them against the runs:

```bash
python -m voicegate.eval.make_paper_assets
python -m voicegate.eval.paper_figs
python -m voicegate.eval.timing_assets
python -m voicegate.eval.check_numbers
```

Run the gate experiments again. Each gives the same `metrics.json` as the released run:

```bash
mkdir -p ../models && cp models_lock/MODEL_LOCK.json ../models/
python scripts/run.py --config configs/exp/E3.yaml        # also E4, E5, E6 and E7
python -m voicegate.gate.fit_gate                         # fusion and thresholds
python -m voicegate.eval.latency_sensitivity
python -m voicegate.eval.timing_stress                    # E11
```

They read `data/scores/`, `checkpoints/`, the planned calls of E2 in `results/`, the synthesis times in
`data/vgclone/<cloner>/results.jsonl` and the measured reply times in `data/adaptive/` (E5). Keep the synthesis times in
place: if they are missing, the code assumes 2.0 s for every clip and owner success comes out too high.

Runs R1 to R9 work the same way. Run `rev_r1_replay` to `rev_r6_bounds` in order, then the `gate` stage of `rev_r7_splice`,
`rev_r8_spoken` and `rev_r9_vc` (commands in the README). They read `results/R0_reproduction/`, the scores and plans in
`results/R7_splice/`, `R8_spoken_commands/` and `R9_voice_conversion/`, and replace the released outputs in place.

`python -m voicegate.gate.eval_gate` writes the error rates of the frozen thresholds on the test owners. The released file was
made before the clips of the held-out cloner were scored. To get the same numbers, move `data/scores/heldout_scores.tsv`
out of the folder first.

## 5. Full pipeline, in order

Each experiment writes `results/<EXP>_<timestamp>/`. After a re-run, put the new folder names in
`voicegate/paper/runs.yaml` and regenerate the assets (Section 4).

| Step | What | Command |
|---|---|---|
| 1 | Data preparation | `python -m voicegate.data.select_owners`; `python -m voicegate.data.extract_clips`; `python -m voicegate.data.commands build`; `python -m voicegate.data.phrase_bank corpus` |
| 2 | Serve the agent LLM | `bash scripts/serve_llm.sh` (stop: `bash scripts/stop_llm.sh`) |
| 3 | E0 agent sanity | `python scripts/run.py --config configs/exp/E0.yaml split=dev variant=genuine` |
| 4 | CM training (stop the LLM server first) | `bash scripts/train_cm.sh` |
| 5 | E1 CM evaluation | `bash scripts/run_exp.sh E1` |
| 6 | Clone generation | `python -m voicegate.attacks.jobs`; `bash scripts/gen_clones.sh f5 vg-f5 f5_cli`; `bash scripts/gen_clones.sh xtts vg-xtts xtts_cli`; `bash scripts/gen_clones.sh cosyvoice2 vg-cosy cosy_cli`; `python -m voicegate.attacks.manifest`; quality check `python -m voicegate.attacks.qc --shard k/4` (k = 0..3) then `--merge`; regenerate flagged clips with `python -m voicegate.attacks.regen --round 1` and `bash scripts/regen_clones.sh 1` |
| 7 | Gate scores, fusion, thresholds | `python -m voicegate.gate.audio_scores`; `python -m voicegate.gate.wake_threshold`; `python -m voicegate.gate.fit_gate`; `python -m voicegate.gate.eval_gate` |
| 8 | E2 threat | `bash scripts/run_exp.sh E2` |
| 9 | E3 main comparison, E4 ablations | `bash scripts/run_exp.sh E3`; `bash scripts/run_exp.sh E4` |
| 10 | E6 channels | `bash scripts/run_channels.sh`; `bash scripts/run_exp.sh E6` |
| 11 | E8 leave-one-cloner-out CM | `bash scripts/run_e8.sh` |
| 12 | E7 transfer, E5 adaptive attacker, E10 cost | `bash scripts/run_transfer_adaptive.sh`, then `bash scripts/run_exp.sh E7`; `bash scripts/run_exp.sh E5`; `bash scripts/run_exp.sh E10` |
| 13 | Example transaction, latency sensitivity | `python -m voicegate.eval.example_trial --attack A:cosyvoice2:ls-1089-T3-03-a__10`; `python -m voicegate.eval.latency_sensitivity` |
| 14 | E11 timing stress test | `python -m voicegate.eval.timing_stress`; `python -m voicegate.eval.timing_assets` |
| 15 | R7 spliced speech | `python -m voicegate.eval.rev_r7_splice` with `words`, `build`, `wordjobs`; in `vg-cosy` `python -m voicegate.attacks.cloners.cosy_stream_cli --jobs $PROJECT_ROOT/results/R7_splice/jobs_words.jsonl --out_dir $PROJECT_ROOT/results/R7_splice/audio/words`; then `s3`, `check`, `score`, `timing_env`, `gate` |
| 16 | R8 spoken commands | LLM server running for the `plan` stage: `python -m voicegate.eval.rev_r8_spoken` with `asr`, `plan`, `gate` |
| 17 | R9 voice conversion | `python -m voicegate.eval.rev_r9_vc sources`; in `vg-cosy` `python -m voicegate.attacks.rev_vc_cli --jobs $PROJECT_ROOT/results/R9_voice_conversion/jobs_vc.jsonl --out_dir $PROJECT_ROOT/results/R9_voice_conversion/audio/vc`; then `score`, `gate` |

## 6. Runs behind the reported numbers

| Experiment | Folder in `results/` |
|---|---|
| E0 agent sanity | `E0_20261201-110321`, `E0_20261201-111244`, `E0_20261201-112234` |
| E1 CM quality | `E1_20261204-201545` (per-seed scores in `cm/`) |
| E2 threat | `E2_20261204-161542` |
| E3 main comparison | `E3_20261210-132521` |
| E4 ablations | `E4_20261210-135146` |
| E5 adaptive attacker | `E5_20261211-071525` |
| E6 channels | `E6_20261210-191528` |
| E7 transfer | `E7_20261211-071751` (plans: `E2_20261210-201447`, `E2_20261210-202453`, `E2_20261210-224153`) |
| E8 leave-one-cloner-out | `E8` |
| E10 cost | `E10_20261211-071700` |
| E11 timing stress test | `timing_stress` |
| E11, more delays, second-device rates | `R3_strong_attacker`, `R4_second_device` |
| E12 replayed, spliced and converted speech | `R1_replay`, `R7_splice`, `R9_voice_conversion` |
| E13 spoken commands | `R8_spoken_commands` |
| Trust window | `R2_trust_window` |
| Guessing and observing the phrase | `R5_phrase_bank` |
| Bounds per tier | `R6_bounds` |
| Rerun of E3, E4 and E11 on the GPU server | `R0_reproduction` |
| Clone quality | `cp4` |
| Latency sensitivity | `latency_sensitivity` |
| Example transaction | `example_trial` |
| Live agreement check | `E3_live_check_20261210-202254` |

`results/REGISTRY.csv` lists every run, including earlier runs marked `superseded`. The status
`draft` is the default that the runner writes; the table above names the runs used in the paper. Each run folder stores its resolved
configuration (`config.yaml`), package versions (`env.txt`) and model revisions (`models.json`).

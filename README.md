# VoiceGate

**Risk-tiered spoken challenges for tool calls of voice-controlled LLM agents under zero-shot voice cloning**

![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![Licence: MIT](https://img.shields.io/badge/code%20licence-MIT-green)

A voice assistant that plans tool calls with a large language model usually trusts whoever is speaking. A cloned voice can
then move money or unlock a door. VoiceGate sits between the planner and the tool executor and checks every planned call in
proportion to its risk. This repository holds the code, configurations, clip lists,
cached scores, timing logs and results of the paper.

[How it works](#how-it-works) · [Results](#results) · [Quick start](#quick-start) · [Layout](#repository-layout) ·
[Full reproduction](REPRODUCE.md) · [Licence](#licence)

## How it works

![VoiceGate architecture: speaker, ASR, LLM planner, VoiceGate and tool executor](docs/architecture.png)

1. **Risk tier.** Each tool has a tier in `voicegate/configs/tools.yaml`. Rules can raise it, and nothing can lower it.
2. **Passive check.** The command audio is scored for speaker match (ASV) and spoofing (CM).
3. **Spoken challenge.** The agent asks for a random phrase that was not used before. The reply is scored for speaker match, spoofing, content
   and reply time.
4. **Fusion.** Logistic regression combines the scores. Riskier tiers have a stricter threshold.
5. **Decision.** ALLOW, DENY or ESCALATE. Only allowed calls reach the executor.

| Tier | Examples | Interaction |
|---|---|---|
| T1 | weather, calendar, music | none |
| T2 | send a message, read emails | challenge only if the passive check is unsure; the check is less strict for 300 s after a passed challenge |
| T3 | transfer money, unlock the door | always one challenge |
| T3+ | large payment, unknown payee, door at night | two challenges |

An error in any component at T2 or above denies the call.

The passive check inside the 300 s window is the variant `voicegate@trust=300,trustfar=0.1`. The plain name `voicegate` in the
configs opens the window without that check. Both give the same outcome in all 18,900 trials of the main comparison (run R2),
and they differ only in sessions of several tasks.

## Results

70 test owners, clean channel, attackers that reply at offline synthesis speed:

| Gate | T3 attack success (%) | Owner task success (%) | Challenges per task |
|---|---:|---:|---:|
| No gate | 84.0 | 99.8 | 0 |
| Voice match at wake-up | 76.5 | 99.2 | 0 |
| **VoiceGate** | **0.02** (1 of 5,600) | **88.5** | 0.94 |

**Read these numbers with their limits.** The defence depends mostly on reply time. The reply times of owners are simulated
(lognormal, median 1.0 s), not measured on people. An attacker who knows the phrase and replies on time passes 20.0% of T3
requests with the strongest cloner, and 52.3% with an instant reply. High-risk actions should therefore also be confirmed on
a second device.

Other attacks on the frozen gate (CosyVoice2 commands, 700 trials per tier; the instant clone has 2,100):

| Reply | Reply time | T2 success (%) | T3 success (%) | Run |
|---|---|---:|---:|---|
| Replay of other recordings, cloned command | 0.5 s (assumed) | 3.1 | 0.7 | R1 |
| Spliced owner words, gaps left | 0.15 s | 7.3 | 0.9 | R7 |
| Spliced owner words, gaps filled by a clone | 0.15 s | 31.1 | 8.0 | R7 |
| Replay of the same phrase | 0.15 s | 67.3 | 44.6 | R7 |
| Voice conversion, conversion time only | 1.33 s | 24.3 | 2.9 | R9 |
| Voice conversion, listening and speaking added | 4.9 s | 1.1 | 0 | R9 |
| Clone that knows the phrase, all reference lengths | 0 s (assumed) | 69.1 | 52.3 | R3 |

A phrase must therefore never be used twice. The loudspeaker and room in all replays are simulated, and the source voice of the
conversion is synthetic.

All tables are in `voicegate/paper/tables/`, the main run is `results/E3_20261210-132521/`, and the
main numbers of runs R0 to R9 are in [results/RESULTS_R0_R9.md](results/RESULTS_R0_R9.md).

## Quick start

This regenerates the tables and data plots of the paper from the released results. It needs Linux, conda and about 10 GB of
disk, but no GPU.

```bash
git clone <repository-url> VoiceGate-Project && cd VoiceGate-Project
find . -name "*.gz" -exec gunzip -k {} \;          # unpack the released results

conda create -y -p ./envs/vg-main -c conda-forge python=3.11 ffmpeg sox pip
conda activate ./envs/vg-main
pip install -r voicegate/requirements.txt          # pinned versions
pip install --no-deps -e voicegate                 # the voicegate package
export PROJECT_ROOT=$PWD

cd voicegate
python -m voicegate.eval.make_paper_assets         # tables       -> paper/tables
python -m voicegate.eval.paper_figs                # data plots   -> paper/figs
python -m voicegate.eval.timing_assets             # timing stress test tables and plot
python -m voicegate.eval.check_numbers             # checks the tables against the released runs
```

The gate experiments can also be run again from the released scores and timing logs. Each takes about a minute on a CPU
and gives the same `metrics.json` as the released run:

```bash
mkdir -p ../models && cp models_lock/MODEL_LOCK.json ../models/
python scripts/run.py --config configs/exp/E3.yaml # main comparison
python scripts/run.py --config configs/exp/E4.yaml # ablations
python scripts/run.py --config configs/exp/E5.yaml # adaptive attacker
python scripts/run.py --config configs/exp/E6.yaml # channels
python scripts/run.py --config configs/exp/E7.yaml # unseen cloner, other verifier, other LLMs
python -m voicegate.eval.latency_sensitivity       # other owner reply times, gate refitted
python -m voicegate.eval.timing_stress             # E11, gate frozen
```

The further attacks and analyses (runs R1 to R9) also start from released scores, plans and timing files. Run them in this order.
They write to `results/R*/` and replace the released files there:

```bash
python -m voicegate.eval.rev_r1_replay             # replay of other recordings
python -m voicegate.eval.rev_r2_trust              # trust window, with and without the passive check
python -m voicegate.eval.rev_r3_strong             # clones with a chosen delay, wrong phrase, other gates
python -m voicegate.eval.rev_r4_second_device      # confirmation on a second device
python -m voicegate.eval.rev_r5_phrases            # guessing and observing the phrase
python -m voicegate.eval.rev_r6_bounds             # confidence bounds per tier
python -m voicegate.eval.rev_r7_splice gate        # spliced speech, replay of the same phrase
python -m voicegate.eval.rev_r8_spoken gate        # spoken commands
python -m voicegate.eval.rev_r9_vc gate            # voice conversion
```

To run the linter and the unit tests:

```bash
bash scripts/get_third_party.sh                    # AASIST, ASVspoof 5 scorer, CosyVoice at fixed commits
mkdir -p ../models/cm/aasist && cp third_party/aasist/config/AASIST.conf ../models/cm/aasist/
make check
```

## Repository layout

```
VoiceGate-Project/
├── README.md               this page
├── REPRODUCE.md            models, datasets, environments and the full run order
├── LICENSE                 MIT, code only
├── THIRD_PARTY.md          terms of the models, datasets and external code
├── docs/                   architecture diagram, detailed folder structure
├── voicegate/
│   ├── voicegate/          Python package
│   │   ├── agent/          speech, LLM planner, tool registry, executor
│   │   ├── gate/           risk rules, challenge, ASV, fusion, policy, baselines
│   │   ├── attacks/        cloning jobs, cloner wrappers, replay, channels, splicing, voice conversion, adaptive attacker
│   │   ├── cm_train/       training and scoring of the spoofing countermeasure
│   │   ├── data/           owners, commands and challenge phrases
│   │   └── eval/           experiments E0 to E11, runs R0 to R9 (rev_*.py), tables and figures
│   ├── configs/            tools, risk rules, gate variants, experiments, agent prompt
│   ├── scripts/            setup, downloads and run scripts
│   ├── tests/              unit tests
│   ├── envs/               lockfiles of every environment
│   ├── models_lock/        repository, revision and licence of every model
│   └── paper/              generated tables and figures, map of the final runs
├── data/                   no audio
│   ├── processed/          owner split, commands, challenge phrases, dataset manifests
│   ├── scores/             cached ASV, CM and content scores of every clip
│   ├── vgclone/            clip lists with checksums, quality checks, synthesis time of every clone
│   └── adaptive/           job lists, scores and measured reply times of the adaptive attacker
├── checkpoints/            fitted fusion models and frozen thresholds
└── results/                one folder per run
```

[docs/structure.md](docs/structure.md) describes every folder. Audio, model weights and trained CM checkpoints are not included. `REPRODUCE.md` explains how to obtain or rebuild them.
Large files are stored with gzip.

## Full reproduction

Running the agent, training the CM and generating clones needs one 48 GB GPU and about 200 GB of disk. Follow
[REPRODUCE.md](REPRODUCE.md).

## Ethics

Only speakers of public, licensed corpora were cloned. No public figure or private person was cloned, and no new data from
people was collected. Use the attack code only on voices you have permission to clone.

## Licence

The code is released under the [MIT licence](LICENSE). It does not cover the third-party models, the corpora or generated
clips. F5-TTS weights and XTTS-v2 are non-commercial, and so are clips made with them. See [THIRD_PARTY.md](THIRD_PARTY.md).

## Citation

Citation details will be added after publication.

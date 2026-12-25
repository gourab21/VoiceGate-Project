# Folder structure

```
VoiceGate-Project/
├── README.md                     overview, main results, quick start
├── REPRODUCE.md                  models, datasets, environments, full run order
├── LICENSE                       MIT, code only
├── THIRD_PARTY.md                terms of models, datasets and external code
├── .condarc  .gitignore  .gitattributes
│
├── docs/                         architecture diagram and this file
│
├── voicegate/                    code
│   ├── voicegate/                Python package
│   │   ├── agent/                ASR wrapper, LLM client, planner loop, tool registry, mock tools, SQLite state
│   │   ├── gate/                 risk tiers, challenges, ASV, CM, content, latency, fusion, policy, gate variants
│   │   ├── cm_train/             XLS-R + AASIST and AASIST models, augmentation, training, scoring
│   │   ├── attacks/              cloner wrappers, replay, channels, splicing, voice conversion, adaptive attacker, clone quality checks
│   │   ├── data/                 owner selection, clip extraction, command scripts, phrase bank
│   │   ├── eval/                 experiments E0 to E11, runs R0 to R9 (rev_*.py), metrics, paper tables and figures, number check
│   │   ├── config.py  runlog.py  config loading, run folders with provenance
│   ├── configs/
│   │   ├── base.yaml             paths, seed, LLM and agent settings
│   │   ├── tools.yaml            the 20 mock tools and their tiers
│   │   ├── risk_rules.yaml       tier escalation rules
│   │   ├── command_templates.json
│   │   ├── prompts/              agent system prompt
│   │   ├── gate/                 gate variants (none, wake_asv, static_asv_cm, challenge_no_cm, always_challenge, voicegate, ablations)
│   │   ├── cm/                   CM training configs
│   │   └── exp/                  one config per experiment (E0 to E10, R8)
│   ├── scripts/                  environment setup, downloads, LLM server, clone generation, experiment runners
│   ├── tests/                    unit tests (make check)
│   ├── envs/                     conda exports (*.yml) and pip freezes (*.txt) per environment
│   ├── models_lock/              MODEL_LOCK.json: model repositories, revisions, licences
│   ├── paper/
│   │   ├── tables/               generated LaTeX tables + JSON sidecars naming their source runs
│   │   ├── figs/                 generated figures (PDF) + JSON sidecars
│   │   └── runs.yaml             which run folder feeds which experiment
│   ├── requirements.txt          installable pinned requirements for vg-main
│   ├── pyproject.toml  Makefile
│
├── results/                      one folder per run
│   ├── E0_* ... E10_*            config.yaml, metrics.json, models.json, env.txt, trials.jsonl(.gz)
│   ├── E3_live_check_*           live-agent agreement check
│   ├── E8/                       leave-one-cloner-out CM
│   ├── cm/                       per-seed CM scores and metrics on ASVspoof 5 dev and eval
│   ├── cm_bf16/                  earlier CM scoring with a full-bf16 model (superseded, kept for completeness)
│   ├── cp4/                      clone quality summaries
│   ├── example_trial/            the attacked transaction shown in the paper
│   ├── latency_sensitivity/      owner acceptance under other genuine-latency assumptions
│   ├── timing_stress/            E11: owner speed, attacker delay, refitted gates, second-device confirmation
│   ├── R0_reproduction/ ... R9_voice_conversion/   further attacks and analyses, each with a README
│   ├── RESULTS_R0_R9.md          main numbers of these runs, with file and key
│   ├── gate/  smoke/  spotcheck/ wake-up threshold scores, model smoke tests, listening-check lists
│   └── REGISTRY.csv              every run with status (final or superseded)
│
├── data/                         no audio
│   ├── processed/
│   │   ├── owners.json           dev and test owners
│   │   ├── owners/               per-owner clip lists
│   │   ├── commands.jsonl        command scripts (genuine and attack)
│   │   ├── phrases.jsonl  phrases_generated.json   challenge phrase bank
│   │   └── asvspoof5/ librispeech/ vctk/ musan/ rirs/   dataset manifests
│   ├── scores/                   cached ASV, CM and content scores per clip (offline gate); bf16/ = superseded scoring
│   ├── vgclone/
│   │   ├── manifest.csv(.gz)  manifest_heldout.csv   every clone: owner, text, reference length, sha1
│   │   ├── qc_all.csv            clone quality checks
│   │   ├── <cloner>/results.jsonl   per-clone synthesis time (attacker reply time in E3, E4, E6 and E7)
│   │   └── replay/manifest.jsonl replay attack list
│   └── adaptive/
│       ├── jobs_ad1.jsonl  jobs_ad2.jsonl  jobs_ad3_words.jsonl   adaptive attacker job lists
│       ├── scores.tsv  prompt_timing.jsonl   reply scores and challenge prompt timing
│       └── ad1/ ad2/ ad3/ ad3_words/timing.jsonl   measured attacker latencies (E5)
│
└── checkpoints/
    ├── fusion/main/              fitted fusion models and frozen per-tier thresholds
    └── gate/                     wake-up voice-match thresholds (ECAPA, WavLM-SV)
```

Files larger than 10 MB are gzip-compressed. Created locally and not part of the release: `models/`, `data/raw/`,
clone and adaptive audio, trained CM checkpoints, `envs/`, `miniforge3/`, `cache/`, `logs/`, `tmp/`,
`voicegate/third_party/`.

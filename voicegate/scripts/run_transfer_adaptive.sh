#!/usr/bin/env bash
# Sequential GPU pipeline for E8, E7 (transfer), the live check of E3 and the clips of E5 (one step at a time, so the E5 timings run on a quiet GPU).
# tmux: tmux new -d -s master "bash scripts/run_transfer_adaptive.sh"   Resumable: each step skips finished work; failures are logged and the next step runs.
source "$(dirname "$0")/vg_env.sh"
cd "$PROJECT_ROOT/voicegate"
LOG="$PROJECT_ROOT/logs/$(date +%F)_master.log"
step() { local name=$1; shift; echo "[$(date +%T)] START $name" | tee -a "$LOG"; "$@" >> "$LOG" 2>&1 && echo "[$(date +%T)] OK    $name" | tee -a "$LOG" || echo "[$(date +%T)] FAIL  $name" | tee -a "$LOG"; }
main() { vg_activate vg-main; "$@"; }
cosy() { vg_activate vg-cosy; export PYTHONPATH="$PROJECT_ROOT/voicegate"; "$@"; }
last() { ls -d "$PROJECT_ROOT"/results/$1_* | tail -1 | xargs basename; }

while tmux has-session -t gen_ho 2>/dev/null || tmux has-session -t chan 2>/dev/null; do sleep 60; done
bash scripts/stop_llm.sh >/dev/null 2>&1
step heldout_scores   main python -m voicegate.attacks.heldout
step e8_loco          bash scripts/run_e8.sh
# --- with the main LLM served: held-out plan, live check of E3
VG_GPU_FRAC=0.5 bash scripts/serve_llm.sh >> "$LOG" 2>&1
step heldout_plan     main python scripts/run.py --config configs/exp/E7_heldout_plan.yaml
step e3_live_check    main python -m voicegate.eval.e3_live_check --n 150
bash scripts/stop_llm.sh >> "$LOG" 2>&1
# --- other LLM backbones
step llm_32b          bash scripts/run_e7_llm.sh qwen3-32b-awq 0.6
step llm_7b           bash scripts/run_e7_llm.sh qwen2.5-7b-awq 0.4
# --- E5 adaptive attacker (nothing else on the GPU)
step ad_prompts       main python -m voicegate.attacks.adaptive prompts
step ad1_stream       cosy python -m voicegate.attacks.cloners.cosy_stream_cli --jobs $PROJECT_ROOT/data/adaptive/jobs_ad1.jsonl --out_dir $PROJECT_ROOT/data/adaptive/ad1
step ad2_stream       cosy python -m voicegate.attacks.cloners.cosy_stream_cli --jobs $PROJECT_ROOT/data/adaptive/jobs_ad2.jsonl --out_dir $PROJECT_ROOT/data/adaptive/ad2
step ad3_jobs         main python -m voicegate.attacks.adaptive wordbank_jobs
step ad3_words        cosy python -m voicegate.attacks.cloners.cosy_stream_cli --jobs $PROJECT_ROOT/data/adaptive/jobs_ad3_words.jsonl --out_dir $PROJECT_ROOT/data/adaptive/ad3_words
step ad3_concat       main python -m voicegate.attacks.adaptive concat
step ad_score         main python -m voicegate.attacks.adaptive score
echo "[$(date +%T)] MASTER DONE" | tee -a "$LOG"

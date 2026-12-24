#!/usr/bin/env bash
# E8 leave-one-cloner-out CM fine-tuning, three folds. Resumable per fold. tmux: tmux new -d -s e8 "bash scripts/run_e8.sh"
source "$(dirname "$0")/vg_env.sh"; vg_activate vg-main
cd "$PROJECT_ROOT/voicegate"
for c in f5 xtts cosyvoice2; do python -m voicegate.cm_train.finetune_ind --hold $c 2>&1 | tee -a "$PROJECT_ROOT/logs/$(date +%F)_e8.log"; done

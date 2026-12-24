#!/usr/bin/env bash
# Run one experiment config in tmux:  tmux new -d -s e4 "bash scripts/run_exp.sh E4"
source "$(dirname "$0")/vg_env.sh"; vg_activate vg-main
export OMP_NUM_THREADS=1
cd "$PROJECT_ROOT/voicegate" && python scripts/run.py --config "configs/exp/$1.yaml" "${@:2}" 2>&1 | tee -a "$PROJECT_ROOT/logs/$(date +%F)_$1.log"

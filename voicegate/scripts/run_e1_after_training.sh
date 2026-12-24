#!/usr/bin/env bash
# Wait until CM training (tmux session "cm") has ended, then run E1. Resumable: finished models/sets are skipped.
# Run in tmux:  tmux new -d -s e1 "bash scripts/run_e1_after_training.sh"
source "$(dirname "$0")/vg_env.sh"; vg_activate vg-main
while tmux has-session -t cm 2>/dev/null; do sleep 300; done
if curl -sf --max-time 3 "$VG_LLM_URL/models" >/dev/null; then echo "[abort] vLLM is serving; stop it first"; exit 1; fi
vg_space || true
cd "$PROJECT_ROOT/voicegate" && python scripts/run.py --config configs/exp/E1.yaml 2>&1 | tee -a "$PROJECT_ROOT/logs/$(date +%F)_E1.log"

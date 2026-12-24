#!/usr/bin/env bash
# Re-score the test items through each channel (E6). Resumable per channel. tmux: tmux new -d -s chan "bash scripts/run_channels.sh"
source "$(dirname "$0")/vg_env.sh"; vg_activate vg-main
cd "$PROJECT_ROOT/voicegate" && python -m voicegate.gate.channel_scores 2>&1 | tee -a "$PROJECT_ROOT/logs/$(date +%F)_channels.log"

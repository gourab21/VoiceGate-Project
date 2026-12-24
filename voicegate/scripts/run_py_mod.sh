#!/usr/bin/env bash
# Run a module in vg-main, logged. tmux new -d -s NAME "bash scripts/run_py_mod.sh <logtag> <module> [args]"
source "$(dirname "$0")/vg_env.sh"; vg_activate vg-main
tag=$1; shift
cd "$PROJECT_ROOT/voicegate" && python -m "$@" 2>&1 | tee -a "$PROJECT_ROOT/logs/$(date +%F)_$tag.log"

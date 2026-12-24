#!/usr/bin/env bash
# E7 downloads (deleted again after the experiments). tmux: tmux new -d -s dl "bash scripts/dl_e7.sh"
source "$(dirname "$0")/vg_env.sh"; vg_activate vg-main
cd "$PROJECT_ROOT"
hf download Qwen/Qwen3-32B-AWQ --local-dir models/llm/qwen3-32b-awq 2>&1 | tail -2
hf download Qwen/Qwen2.5-7B-Instruct-AWQ --local-dir models/llm/qwen2.5-7b-awq 2>&1 | tail -2
hf download ResembleAI/chatterbox --local-dir models/tts/heldout 2>&1 | tail -2
echo DOWNLOADS_DONE

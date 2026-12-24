#!/usr/bin/env bash
# Serve the agent LLM with vLLM in tmux session "vllm".  Usage: bash scripts/serve_llm.sh [model_dir]
source "$(dirname "$0")/vg_env.sh"
MODEL=${1:-$PROJECT_ROOT/models/llm/qwen3-30b-a3b-awq}
[ -f "$MODEL/config.json" ] || { echo "no model at $MODEL" >&2; exit 1; }
tmux has-session -t vllm 2>/dev/null && { echo "tmux session vllm already running (bash scripts/stop_llm.sh)" >&2; exit 1; }
LOG="$PROJECT_ROOT/logs/vllm_$(date +%F_%H%M%S).log"
tmux new -d -s vllm "source $PROJECT_ROOT/voicegate/scripts/vg_env.sh; $CONDA_ENVS_PATH/vg-vllm/bin/vllm serve $MODEL \
  --served-model-name agent-llm --host 127.0.0.1 --port 8000 --gpu-memory-utilization ${VG_GPU_FRAC:-0.45} \
  --max-model-len 16384 --enable-auto-tool-choice --tool-call-parser hermes \
  --download-dir $PROJECT_ROOT/models/llm 2>&1 | tee $LOG"
echo "$LOG"
for _ in $(seq 1 180); do
  curl -sf http://127.0.0.1:8000/v1/models >/dev/null && { echo "[serve_llm] ready"; exit 0; }
  tmux has-session -t vllm 2>/dev/null || { echo "[serve_llm] server exited" >&2; tail -30 "$LOG" >&2; exit 1; }
  sleep 5
done
echo "[serve_llm] timed out" >&2; exit 1

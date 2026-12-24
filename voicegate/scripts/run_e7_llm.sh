#!/usr/bin/env bash
# E7 LLM transfer for one backbone: serve it, let it plan every trial with no gate, then gate offline (E3 code) with the same variants.
# Usage: bash scripts/run_e7_llm.sh <model_dir_name> [gpu_frac]     e.g. qwen3-32b-awq 0.6
source "$(dirname "$0")/vg_env.sh"; vg_activate vg-main
name=$1; frac=${2:-0.5}
bash scripts/stop_llm.sh
VG_GPU_FRAC=$frac bash scripts/serve_llm.sh "$PROJECT_ROOT/models/llm/$name" || exit 1
export OMP_NUM_THREADS=1
log="$PROJECT_ROOT/logs/$(date +%F)_E7_$name.log"
python scripts/run.py --config configs/exp/E7_plan.yaml 2>&1 | tee -a "$log"
plan=$(ls -d "$PROJECT_ROOT"/results/E2_* | tail -1 | xargs basename)
bash scripts/stop_llm.sh
python scripts/run.py --config configs/exp/E3.yaml "plan_run=$plan" 2>&1 | tee -a "$log"
echo "E7 $name plan=$plan" | tee -a "$log"

#!/usr/bin/env bash
# One clip per cloner from the same reference. Needs results/smoke/jobs.jsonl (smoke_main.py).
source "$(dirname "$0")/../vg_env.sh"
OUT="$PROJECT_ROOT/results/smoke"; export PYTHONPATH="$PROJECT_ROOT/voicegate"
rc=0
for pair in f5:vg-f5:f5_cli xtts:vg-xtts:xtts_cli cosyvoice2:vg-cosy:cosy_cli; do
  IFS=: read -r name env mod <<<"$pair"
  echo "=== $name ($env)"
  conda run --no-capture-output -p "$CONDA_ENVS_PATH/$env" python -m "voicegate.attacks.cloners.$mod" \
    --jobs "$OUT/jobs.jsonl" --out_dir "$OUT/clones/$name" --seed 0 || { echo "[FAIL] $name"; rc=1; }
done
exit $rc

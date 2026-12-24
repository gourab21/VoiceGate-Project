#!/usr/bin/env bash
# Generate cloned commands and challenge replies for one cloner. Resumable (finished WAVs are skipped).
# Usage (one tmux session per cloner, they share the GPU):
#   tmux new -d -s gen_f5 "bash scripts/gen_clones.sh f5 vg-f5 f5_cli"
#   tmux new -d -s gen_xtts "bash scripts/gen_clones.sh xtts vg-xtts xtts_cli"
#   tmux new -d -s gen_cosy "bash scripts/gen_clones.sh cosyvoice2 vg-cosy cosy_cli"
# Parallel workers for a slow cloner: add a shard "k/n" as 4th argument (k = 0..n-1), e.g. ... cosy_cli 0/3
source "$(dirname "$0")/vg_env.sh"
name=$1; env=$2; mod=$3; shard=${4:-}     # optional shard "k/n": only every n-th unfinished job, starting at k (parallel workers)
export PYTHONPATH="$PROJECT_ROOT/voicegate"
tag=$name${shard:+_shard${shard%/*}}
log="$PROJECT_ROOT/logs/$(date +%F)_gen_$tag.log"
jobs="$PROJECT_ROOT/data/vgclone/jobs/$name.jsonl"
if [ -n "$shard" ]; then
  jobs="$PROJECT_ROOT/data/vgclone/jobs/$tag.jsonl"
  python3 - "$PROJECT_ROOT/data/vgclone/jobs/$name.jsonl" "$PROJECT_ROOT/data/vgclone/$name" "$jobs" "${shard%/*}" "${shard#*/}" <<'PY'
import json, sys
from pathlib import Path
src, out, dst, k, n = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
todo = [l for l in src.read_text().splitlines() if l.strip() and not (out / f"{json.loads(l)['job_id']}.wav").exists()]
dst.write_text("".join(l + "\n" for i, l in enumerate(todo) if i % n == k))
PY
fi
for attempt in 1 2 3 4 5; do
  vg_space >/dev/null || { echo "[abort] disk space low" | tee -a "$log"; exit 1; }
  if curl -sf --max-time 3 "$VG_LLM_URL/models" >/dev/null; then echo "[note] vLLM is serving (shares the GPU)" | tee -a "$log"; fi
  echo "[gen] $tag attempt $attempt $(date '+%F %T')" | tee -a "$log"
  conda run --no-capture-output -p "$CONDA_ENVS_PATH/$env" python -m "voicegate.attacks.cloners.$mod" \
    --jobs "$jobs" --out_dir "$PROJECT_ROOT/data/vgclone/$name" --seed 0 >> "$log" 2>&1 && { echo "[gen] $tag ALL DONE" | tee -a "$log"; exit 0; }
  echo "[gen] $tag attempt $attempt failed" | tee -a "$log"; sleep 30
done
exit 1

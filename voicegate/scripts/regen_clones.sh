#!/usr/bin/env bash
# Usage: bash scripts/regen_clones.sh <round>   (after: python -m voicegate.attacks.regen --round <round>)
# Synthesises the moved clips again with seed=<round> (per-job seeds differ from the first attempt), then rebuilds the
# manifest and re-checks exactly those clips; run `python -m voicegate.attacks.qc --merge` afterwards.
source "$(dirname "$0")/vg_env.sh"
r=$1; export PYTHONPATH="$PROJECT_ROOT/voicegate"; V="$PROJECT_ROOT/data/vgclone"
for pair in f5:vg-f5:f5_cli xtts:vg-xtts:xtts_cli cosyvoice2:vg-cosy:cosy_cli; do
  IFS=: read -r name env mod <<<"$pair"
  [ -f "$V/jobs/${name}_regen$r.jsonl" ] || continue
  ( conda run --no-capture-output -p "$CONDA_ENVS_PATH/$env" python -m "voicegate.attacks.cloners.$mod" \
      --jobs "$V/jobs/${name}_regen$r.jsonl" --out_dir "$V/$name" --seed "$r" >> "$PROJECT_ROOT/logs/$(date +%F)_regen${r}_$name.log" 2>&1 ) &
done
wait
vg_activate vg-main; cd "$PROJECT_ROOT/voicegate"
python -m voicegate.attacks.manifest
python -m voicegate.attacks.qc --redo "$V/qc_redo.txt" --round "$r"
python -m voicegate.attacks.qc --merge

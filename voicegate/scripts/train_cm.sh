#!/usr/bin/env bash
# Train all CM runs one after another. Resumable: finished runs are skipped, interrupted ones continue.
#   tmux new -d -s cm "bash scripts/train_cm.sh"
source "$(dirname "$0")/vg_env.sh"; vg_activate vg-main
cd "$PROJECT_ROOT/voicegate" || exit 1
export OMP_NUM_THREADS=1
fail=0
for job in xlsr_aasist:0 aasist:0 xlsr_aasist:1 aasist:1 xlsr_aasist:2 aasist:2 xlsr_aasist_nocodec:0; do
  cfg=${job%:*}; seed=${job#*:}; run="${cfg}_s${seed}"; log="$PROJECT_ROOT/logs/cm_${run}.log"
  [ -f "$PROJECT_ROOT/checkpoints/cm/$run/DONE" ] && { echo "[skip] $run"; continue; }
  vg_space || { echo "[abort] low disk space"; exit 1; }
  if curl -sf -m 3 "$VG_LLM_URL/models" >/dev/null; then echo "[abort] vLLM is serving; stop it first"; exit 1; fi
  ok=0
  for attempt in 1 2 3; do
    echo "[train] $run attempt $attempt $(date '+%F %T')" | tee -a "$log"
    python -m voicegate.cm_train.train --config "configs/cm/$cfg.yaml" "seed=$seed" 2>&1 | tee -a "$log"
    [ -f "$PROJECT_ROOT/checkpoints/cm/$run/DONE" ] && { ok=1; break; }
    sleep 60
  done
  [ $ok -eq 1 ] || { echo "[FAIL] $run (see $log)"; fail=1; }
done
[ $fail -eq 0 ] && echo "[cm] ALL DONE" || echo "[cm] FINISHED WITH FAILURES"

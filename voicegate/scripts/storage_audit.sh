#!/usr/bin/env bash
source "$(dirname "$0")/vg_env.sh" >/dev/null
echo "== Project disk usage =="; du -sh "$PROJECT_ROOT"/{miniforge3,envs,cache,models,data,checkpoints,results,logs,tmp} 2>/dev/null
df -h "$PROJECT_ROOT" /
echo "== Home leak check =="
du -sh ~/.cache ~/.conda ~/.local/lib ~/.cache/huggingface ~/.cache/torch ~/.cache/pip 2>/dev/null
echo "== SSD scratch =="; [ -n "$SSD_SCRATCH" ] && du -sh "$SSD_SCRATCH" 2>/dev/null || echo "disabled"
vg_space

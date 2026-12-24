#!/usr/bin/env bash
# Source this file from the release root:  source voicegate/scripts/vg_env.sh
# Points every cache, env and temp dir at PROJECT_ROOT (default: the folder that contains voicegate/).

export PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export SSD_SCRATCH=""
[ -d "$PROJECT_ROOT" ] || { echo "ERROR: $PROJECT_ROOT missing" >&2; return 1 2>/dev/null || exit 1; }

# Drop the user's home Miniconda from PATH so it never gets used by mistake.
export PATH="$(echo "$PATH" | tr ':' '\n' | grep -v "$HOME/miniconda3" | paste -sd: -)"
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_EXE CONDA_PYTHON_EXE _CE_M _CE_CONDA

# conda / mamba
export CONDA_ROOT="$PROJECT_ROOT/miniforge3"
export CONDARC="$PROJECT_ROOT/.condarc"
export CONDA_PKGS_DIRS="$PROJECT_ROOT/cache/conda_pkgs"
export CONDA_ENVS_PATH="$PROJECT_ROOT/envs"
export MAMBA_ROOT_PREFIX="$CONDA_ROOT"
[ -f "$CONDA_ROOT/etc/profile.d/conda.sh" ] && source "$CONDA_ROOT/etc/profile.d/conda.sh"

# pip / uv
export PIP_CACHE_DIR="$PROJECT_ROOT/cache/pip"
export UV_CACHE_DIR="$PROJECT_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$PROJECT_ROOT/cache/uv_python"
export PYTHONNOUSERSITE=1
export PIP_REQUIRE_VIRTUALENV=1

# Hugging Face / ModelScope
export HF_HOME="$PROJECT_ROOT/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_XET_CACHE="$HF_HOME/xet"
export HF_HUB_DISABLE_TELEMETRY=1
export MODELSCOPE_CACHE="$PROJECT_ROOT/cache/modelscope"

# torch / compilers / GPU caches
export TORCH_HOME="$PROJECT_ROOT/cache/torch"
export TORCH_EXTENSIONS_DIR="$PROJECT_ROOT/cache/torch/extensions"
export TRITON_CACHE_DIR="$PROJECT_ROOT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$PROJECT_ROOT/cache/inductor"
export VLLM_CACHE_ROOT="$PROJECT_ROOT/cache/vllm"
export CUDA_CACHE_PATH="$PROJECT_ROOT/cache/nv"
export NUMBA_CACHE_DIR="$PROJECT_ROOT/cache/numba"

# generic caches and temp
export XDG_CACHE_HOME="$PROJECT_ROOT/cache/xdg"
export XDG_DATA_HOME="$PROJECT_ROOT/cache/xdg_data"     # coqui-tts stores models here
export TTS_HOME="$PROJECT_ROOT/models/tts/coqui"
export MPLCONFIGDIR="$PROJECT_ROOT/cache/matplotlib"
export NLTK_DATA="$PROJECT_ROOT/cache/nltk"
export TMPDIR="$PROJECT_ROOT/tmp"; export TMP="$TMPDIR"; export TEMP="$TMPDIR"

# behaviour
export COQUI_TOS_AGREED=1                         # CPML accepted (XTTS-v2, non-commercial)
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0
export VG_LLM_URL="http://127.0.0.1:8000/v1"

# disk-space guard thresholds (GB)
export VG_MIN_FREE_GB=${VG_MIN_FREE_GB:-40}
export VG_MIN_FREE_SYS_GB=${VG_MIN_FREE_SYS_GB:-30}

mkdir -p "$CONDA_PKGS_DIRS" "$CONDA_ENVS_PATH" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$HF_HUB_CACHE" \
  "$HF_DATASETS_CACHE" "$MODELSCOPE_CACHE" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" \
  "$VLLM_CACHE_ROOT" "$CUDA_CACHE_PATH" "$NUMBA_CACHE_DIR" "$XDG_CACHE_HOME" "$XDG_DATA_HOME" \
  "$MPLCONFIGDIR" "$NLTK_DATA" "$TMPDIR" "$PROJECT_ROOT/logs" "$PROJECT_ROOT/models" \
  "$PROJECT_ROOT/data/raw" "$PROJECT_ROOT/results" "$PROJECT_ROOT/checkpoints"

vg_activate() { conda activate "$CONDA_ENVS_PATH/$1"; }   # usage: vg_activate vg-main

# vg_space: print free GB on the project disk and the system disk; returns 1 if below thresholds.
vg_space() {
  local d1 sys rc=0
  d1=$(df -BG --output=avail "$PROJECT_ROOT" | tail -1 | tr -dc 0-9)
  sys=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
  echo "[vg_space] disk free: ${d1}G (min $VG_MIN_FREE_GB)   system disk free: ${sys}G (min $VG_MIN_FREE_SYS_GB)"
  [ "$d1" -lt "$VG_MIN_FREE_GB" ] && { echo "[vg_space] WARNING: project disk low on space" >&2; rc=1; }
  [ "$sys" -lt "$VG_MIN_FREE_SYS_GB" ] && { echo "[vg_space] WARNING: system disk low on space" >&2; rc=1; }
  return $rc
}

export VG_ENV_OK=1
echo "[vg_env] PROJECT_ROOT=$PROJECT_ROOT  TMPDIR=$TMPDIR  HF_HOME=$HF_HOME"

#!/usr/bin/env bash
# Create the project conda envs (resumable: an env with a .vg_done marker is skipped).
# Usage: bash scripts/setup_envs.sh [env ...]     (default: vg-main vg-vllm vg-f5 vg-cosy)
set -eo pipefail
source "$(dirname "$0")/vg_env.sh"
REPO="$PROJECT_ROOT/voicegate"
ENVS=("$@"); [ ${#ENVS[@]} -eq 0 ] && ENVS=(vg-main vg-vllm vg-f5 vg-cosy)

lock() {  # export lockfiles
  local name=$1 p="$CONDA_ENVS_PATH/$1"
  conda env export -p "$p" > "$REPO/envs/$name.yml"
  PIP_REQUIRE_VIRTUALENV=0 "$p/bin/python" -m pip freeze > "$REPO/envs/$name.txt"
  touch "$p/.vg_done"; echo "[setup] $name done"; vg_space || true
}
mk() {  # create base env
  local name=$1 py=$2; shift 2
  [ -d "$CONDA_ENVS_PATH/$name" ] || conda create -y -p "$CONDA_ENVS_PATH/$name" "python=$py" "$@"
}
pipi() { local name=$1; shift; PIP_REQUIRE_VIRTUALENV=0 "$CONDA_ENVS_PATH/$name/bin/python" -m pip install "$@"; }

for name in "${ENVS[@]}"; do
  [ -f "$CONDA_ENVS_PATH/$name/.vg_done" ] && { echo "[setup] $name exists, skip"; continue; }
  vg_space || { echo "[setup] low disk space, aborting" >&2; exit 1; }
  echo "[setup] ==== $name ===="
  case $name in
    vg-main)
      mk vg-main 3.11 ffmpeg sox pip
      pipi vg-main torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
      pipi vg-main transformers speechbrain faster-whisper openai pydantic omegaconf pandas scikit-learn \
        scipy matplotlib seaborn soundfile librosa jiwer kokoro misaki[en] fastapi uvicorn httpx tqdm pytest ruff \
        pyloudnorm huggingface_hub[cli] webrtcvad-wheels \
        https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
      pipi vg-main -e "$REPO"
      ;;
    vg-vllm)
      mk vg-vllm 3.11 pip
      pipi vg-vllm "vllm[audio]==0.34.0"
      ;;
    vg-f5)
      mk vg-f5 3.11 ffmpeg pip
      pipi vg-f5 torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
      pipi vg-f5 f5-tts
      ;;
    vg-xtts)
      mk vg-xtts 3.11 ffmpeg pip
      pipi vg-xtts torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
      pipi vg-xtts coqui-tts six "transformers>=4.57,<5"   # six undeclared; transformers 5 breaks XTTS generation
      ;;
    vg-cosy)
      mk vg-cosy 3.10 ffmpeg sox pip
      TP="$REPO/third_party/CosyVoice"
      [ -d "$TP" ] || git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git "$TP"
      git -C "$TP" rev-parse HEAD > "$REPO/envs/vg-cosy.commit"
      # inference-only: drop deepspeed (training) and tensorrt (optional, multi-GB)
      grep -vE "^(deepspeed|tensorrt)" "$TP/requirements.txt" > "$REPO/envs/vg-cosy.requirements.txt"
      pipi vg-cosy "setuptools<70" wheel
      pipi vg-cosy --no-build-isolation openai-whisper==20231117
      pipi vg-cosy -r "$REPO/envs/vg-cosy.requirements.txt"
      ;;
  esac
  lock "$name"
done
echo "[setup] all requested envs finished"

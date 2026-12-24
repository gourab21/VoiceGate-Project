#!/usr/bin/env bash
# Environment for the held-out cloner (Chatterbox, MIT). tmux: tmux new -d -s envho "bash scripts/make_env_ho.sh"
source "$(dirname "$0")/vg_env.sh"
conda create -y -n vg-ho python=3.11 2>&1 | tail -2
vg_activate vg-ho
pip install chatterbox-tts soundfile 2>&1 | tail -5
python -c "import chatterbox, torch; print('chatterbox ok', torch.__version__, torch.cuda.is_available())"
pip freeze > "$PROJECT_ROOT/voicegate/envs/vg-ho.txt"
echo ENV_DONE

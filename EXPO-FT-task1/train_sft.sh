#!/usr/bin/env bash
set -euo pipefail
D=/root/disk/Residual-RL/EXPO-FT-libero90-task1
export HF_LEROBOT_HOME="$D/data/hf_lerobot"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TOKENIZERS_PARALLELISM=false
export OPENPI_TASK1_DISABLE_REMAT=1
cd "$D/expo-ft/expo_ft/agents/vla/openpi"
exec "$D/.venv/bin/python" -u "$D/train_sft_fast.py" expo_pi05_libero90_task1_lora --exp-name task1_pi05_lora_seed0 "$@"

#!/usr/bin/env bash
set -euo pipefail

D=/root/disk/Residual-RL/EXPO-FT-libero90-task1
session=expo_sft_task1_50k
checkpoint_dir="$D/checkpoints/sft/expo_pi05_libero90_task1_lora/task1_pi05_lora_seed0"
log="$D/logs/train_50k_frozen_siglip_b16.log"

if tmux has-session -t "$session" 2>/dev/null; then
    echo "Training session already exists: $session" >&2
    exit 1
fi

latest=$(find "$checkpoint_dir" -mindepth 2 -maxdepth 2 -name _CHECKPOINT_METADATA -printf '%h\n' | sort -V | tail -1)
if [[ -z "$latest" || ! -d "$latest/params" || ! -d "$latest/train_state" ]]; then
    echo "No complete checkpoint found in $checkpoint_dir" >&2
    exit 1
fi

echo "Resuming from $latest with global batch 16 (8 x 2), target 50000 updates."
tmux new-session -d -s "$session" "exec $D/train_sft.sh --batch-size 16 --num-train-steps 50000 --resume >> $log 2>&1"
echo "Started tmux session $session. Log: $log"


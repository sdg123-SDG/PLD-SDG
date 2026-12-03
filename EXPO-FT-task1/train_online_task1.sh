#!/usr/bin/env bash
set -euo pipefail
D=/root/disk/Residual-RL/EXPO-FT-libero90-task1
E="$D/expo-ft"
SFT="$D/checkpoints/sft/expo_pi05_libero90_task1_lora/task1_pi05_lora_seed0/26000"
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
cd "$E"
exec "$D/.venv/bin/python" -u train_pi_robo.py \
  --config_task=configs/task/libero90_task1.py \
  --dataset_path="$D/data/raw/task1.hdf5" --num_data=10 \
  --config=configs/model/expo_ft_pi_config.py \
  --config.pi05_config_name=expo_pi05_libero90_task1_lora \
  --config.pi05_weight_loader_path="$SFT/params" \
  --config.pi05_assets_dir="$SFT/assets" --config.pi05_asset_id=local/libero90_task1 \
  --run_name=task1_sft26000_seed7 --output_dir="$D/online" \
  --client_host=127.0.0.1 --client_port=18102 --seed=7 \
  --fsdp_devices=1 --replan_steps=8 --update_type=episode --num_updates=3 \
  --offline_ratio=0 --batch_size=64 --utd_ratio=20 \
  --checkpoint_model --checkpoint_buffer --checkpoint_interval=2000 --notqdm "$@"


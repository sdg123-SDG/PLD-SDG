#!/usr/bin/env bash
set -euo pipefail
D=/root/disk/Residual-RL/EXPO-FT-libero90-task1
export PYTHONPATH="/root/host/sdg/LIBERO:/root/disk/SDG-VLA-V6/EXPO-FT/.smoke/transport-deps:$D/expo-ft/expo_ft/agents/vla/openpi/packages/openpi-client/src"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
exec /root/host/sdg/envs/libero-sim/bin/python -u "$D/libero_online_client.py" --port 18102


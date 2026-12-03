from pathlib import Path
import logging
from openpi.policies import policy_config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training.config import get_config

logging.basicConfig(level=logging.INFO)
root = Path("/root/disk/Residual-RL/EXPO-FT-libero90-task1")
checkpoint = root / "checkpoints/sft/expo_pi05_libero90_task1_lora/task1_pi05_lora_seed0/26000"
policy = policy_config.create_trained_policy(get_config("expo_pi05_libero90_task1_lora"), checkpoint)
WebsocketPolicyServer(policy=policy, host="127.0.0.1", port=19876, metadata=policy.metadata).serve_forever()


import numpy as np
from ml_collections import ConfigDict

PROMPT = "close the top drawer of the cabinet and put the black bowl on top of it"

def get_config():
    return ConfigDict(dict(
        env_type="libero90_task1", language_instruction=PROMPT,
        control_hz=20, example_action=np.array([0.] * 6 + [-1.], dtype=np.float32),
        edit_action_xyzg=False, critic_camera_keys=("base_0_rgb", "left_wrist_0_rgb"),
    ))

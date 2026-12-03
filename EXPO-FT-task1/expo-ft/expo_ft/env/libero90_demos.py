import h5py
import numpy as np


def load_task1_demos(path, prompt, num_data):
    data = []
    with h5py.File(path, "r") as source:
        episodes = source["data"]
        names = sorted(episodes, key=lambda name: int(name.split("_")[1]))
        for name in (names[:num_data] if num_data else names):
            demo = episodes[name]
            obs = demo["obs"]
            actions = np.asarray(demo["actions"][1:], dtype=np.float32)
            states = np.concatenate((obs["ee_states"][:-1], obs["gripper_states"][:-1]), axis=-1).astype(np.float32)
            images = np.ascontiguousarray(obs["agentview_rgb"][:-1][:, ::-1, ::-1])
            wrists = np.ascontiguousarray(obs["eye_in_hand_rgb"][:-1][:, ::-1, ::-1])
            if states.shape != (len(actions), 8) or actions.shape[1:] != (7,) or not np.isfinite(actions).all():
                raise ValueError(f"Invalid Task 1 demonstration {name}")
            for i, action in enumerate(actions):
                done = i == len(actions) - 1
                data.append(dict(observations=dict(image=images[i], wrist_image=wrists[i],
                                                   state=states[i], prompt=prompt),
                                 actions=action, dones=done, rewards=float(done), masks=float(not done)))
    return data

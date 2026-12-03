"""LIBERO observation/action boundary for OpenPI; online EXPO transport remains future work."""
import numpy as np

def to_openpi(obs, task):
    rs = obs["robot_state"]
    q = np.asarray(rs["eef"]["quat"], dtype=np.float32)
    w = np.clip(q[3], -1.0, 1.0)
    den = np.sqrt(max(1.0 - float(w*w), 0.0))
    axis_angle = np.zeros(3, dtype=np.float32) if den <= 1e-10 else q[:3] / den * (2*np.arccos(w))
    state = np.concatenate((rs["eef"]["pos"], axis_angle, rs["gripper"]["qpos"])).astype(np.float32)
    if state.shape != (8,) or not np.isfinite(state).all(): raise ValueError("invalid robot state")
    return {"observation/image": np.ascontiguousarray(obs["pixels"]["image"][::-1,::-1]),
            "observation/wrist_image": np.ascontiguousarray(obs["pixels"]["image2"][::-1,::-1]),
            "observation/state": state, "prompt": task}

def to_libero_action(action):
    a = np.asarray(action, dtype=np.float32)
    if a.shape != (7,) or not np.isfinite(a).all(): raise ValueError("expected finite 7D action")
    return a


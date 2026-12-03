import argparse
from pathlib import Path
import sys
import time

import numpy as np
from openpi_client import msgpack_numpy
from websockets.sync.client import connect
from websockets.exceptions import ConnectionClosed

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from pld.envs import LiberoTaskEnv
from libero_adapter import to_openpi, to_libero_action


class Task1Client:
    def __init__(self, seed):
        self.env = LiberoTaskEnv("libero_90", 1, 128, 400, 10)
        self.seed = seed
        self.episode = 0
        self.raw = None
        self.info = dict(done=False, reward=0., success=False, mask=1.)

    def observation(self):
        x = to_openpi(self.raw, self.env.language)
        return dict(image=x["observation/image"], wrist_image=x["observation/wrist_image"],
                    state=x["observation/state"], prompt=x["prompt"])

    def handle(self, request):
        op = request["operation"]
        if op == "create_env":
            return dict(env_id="libero90-task1", task_description=self.env.language)
        if op == "reset":
            self.raw = self.env.reset(self.episode, seed=self.seed if self.episode == 0 else None)
            self.episode += 1
            self.info = dict(done=False, reward=0., success=False, mask=1.)
            return dict(observation=self.observation(), done=False)
        if op == "step":
            if self.info["done"]:
                raise RuntimeError("LIBERO reset required after terminal transition")
            action = np.clip(to_libero_action(request["action"]), -1., 1.)
            self.raw, reward, terminated, truncated, info = self.env.step(action)
            done = bool(terminated or truncated)
            self.info = dict(done=done, reward=float(reward), success=bool(info["is_success"]),
                             mask=float(not done))
            if done:
                print(f"LIBERO sim episode={self.episode} steps={self.env.t} success={self.info['success']}", flush=True)
            return dict(action=action, action_type="policy")
        if op == "get_observation":
            return dict(observation=self.observation(), **self.info)
        if op == "get_info_for_step":
            return self.info
        if op == "render":
            return dict(frame=self.observation()["image"])
        raise ValueError(f"Unsupported operation {op}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    client = Task1Client(args.seed)
    packer = msgpack_numpy.Packer()
    try:
        while True:
            try:
                with connect(f"ws://127.0.0.1:{args.port}", compression=None, max_size=None) as conn:
                    print("Connected LIBERO-90 Task 1 rollout client", flush=True)
                    for message in conn:
                        try:
                            reply = client.handle(msgpack_numpy.unpackb(message))
                        except Exception as exc:
                            print(f"Rollout error: {exc!r}", flush=True)
                            reply = dict(status="error", message=str(exc))
                        conn.send(packer.pack(reply))
            except (OSError, ConnectionClosed):
                time.sleep(2)
    finally:
        client.env.close()


if __name__ == "__main__":
    main()

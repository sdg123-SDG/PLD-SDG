import json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path("/root/disk/Residual-RL/EXPO-FT-libero90-task1")
OUT = ROOT / "eval_task1_step26000_50"
sys.path[:0] = [str(ROOT), "/root/disk/Residual-RL", str(ROOT/"expo-ft/expo_ft/agents/vla/openpi/packages/openpi-client/src"), "/root/disk/SDG-VLA-V6/EXPO-FT/.smoke/transport-deps", "/root/host/sdg/LIBERO"]
from pld.envs import LiberoTaskEnv
from libero_adapter import to_openpi
from openpi_client.websocket_client_policy import WebsocketClientPolicy

def main():
    OUT.mkdir(exist_ok=True)
    policy = WebsocketClientPolicy("127.0.0.1", 19876)
    env = LiberoTaskEnv("libero_90", 1, 128, 400, 10)
    assert len(env.init_states) >= 50, f"Only {len(env.init_states)} distinct initial states"
    result = []
    try:
        for i in range(50):
            obs = env.reset(i, seed=7)
            images, wrists, states, actions, rewards, next_states = [], [], [], [], [], []
            q = []
            for step in range(400):
                x = to_openpi(obs, env.language)
                images.append(x["observation/image"].copy())
                wrists.append(x["observation/wrist_image"].copy())
                states.append(x["observation/state"].copy())
                if not q:
                    plan = np.asarray(policy.infer(x)["actions"], np.float32)
                    assert plan.ndim == 2 and plan.shape[0] >= 5 and plan.shape[1] == 7 and np.isfinite(plan).all()
                    q = list(plan[:5])
                act = q.pop(0)
                obs, reward, terminated, truncated, info = env.step(act)
                actions.append(act)
                rewards.append(reward)
                next_states.append(to_openpi(obs, env.language)["observation/state"])
                if terminated or truncated:
                    break
            success = bool(info["is_success"])
            record = {"episode":i, "init_state_index":i, "steps":len(actions), "success":success, "terminated":bool(terminated), "truncated":bool(truncated)}
            np.savez_compressed(OUT / f"episode_{i:03d}.npz", image=np.stack(images), wrist_image=np.stack(wrists), state=np.stack(states), action=np.stack(actions), reward=np.array(rewards), next_state=np.stack(next_states), success=success, terminated=terminated, truncated=truncated)
            result.append(record)
            summary = {"checkpoint_step":26000,"suite":"libero_90","task_id":1,"instruction":env.language,"seed":7,"warmup_steps":10,"replan_steps":5,"max_steps":400,"episodes":result,"successes":sum(x["success"] for x in result),"completed":len(result),"rate":sum(x["success"] for x in result)/len(result)}
            temp=OUT/"results.json.tmp"
            temp.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
            temp.replace(OUT/"results.json")
            print(json.dumps(record), "progress",len(result),"/50", "successes",summary["successes"],flush=True)
    finally:
        env.close()
    print("FINISHED",json.dumps(summary,ensure_ascii=False),flush=True)

if __name__ == "__main__":
    main()



import json, hashlib
from pathlib import Path
import h5py, numpy as np
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
D=Path("/root/disk/Residual-RL/EXPO-FT-libero90-task1")
root=Path("/root/disk/Residual-RL/data/libero90_8tasks")
rec=json.loads((root/"manifest.json").read_text())["files"][0]
path=D/"data/raw/task1.hdf5"
sha=hashlib.file_digest(open(path,"rb"),"sha256").hexdigest()
assert sha==rec["sha256"]
features={"image":{"dtype":"image","shape":(128,128,3),"names":["height","width","channel"]}, "wrist_image":{"dtype":"image","shape":(128,128,3),"names":["height","width","channel"]}, "state":{"dtype":"float32","shape":(8,),"names":["state"]}, "actions":{"dtype":"float32","shape":(7,),"names":["actions"]}}
out=D/"data/hf_lerobot/local/libero90_task1"
if out.exists(): raise RuntimeError(f"Refusing existing output {out}")
ds=LeRobotDataset.create(repo_id="local/libero90_task1",root=out,fps=20,robot_type="panda",features=features,use_videos=False,image_writer_threads=8)
counts=[]
with h5py.File(path,"r") as f:
 assert json.loads(f["data"].attrs["env_args"])["env_kwargs"]["control_freq"]==20
 for key in sorted(f["data"],key=lambda k:int(k.split("_")[1])):
  d=f["data"][key]; a=np.asarray(d["actions"][1:],dtype=np.float32)
  state=np.concatenate((d["obs/ee_states"][:-1],d["obs/gripper_states"][:-1]),axis=-1).astype(np.float32)
  assert state.shape==(len(a),8) and np.isfinite(a).all() and np.isfinite(state).all()
  for t in range(len(a)):
   ds.add_frame({"image":np.ascontiguousarray(d["obs/agentview_rgb"][t][::-1,::-1,:]),"wrist_image":np.ascontiguousarray(d["obs/eye_in_hand_rgb"][t][::-1,::-1,:]),"state":state[t],"actions":a[t],"task":rec["language"]})
  ds.save_episode(); counts.append(len(a)); print(key,len(a),flush=True)
(D/"data/conversion_manifest.json").write_text(json.dumps({"source":str(path),"sha256":sha,"source_revision":"f13aa24a3da8c43c7225569f28c562979fa0e35a","task_id":1,"fps":20,"episodes":len(counts),"frames":sum(counts),"lengths":counts,"image_transform":"rotate 180 degrees exactly once","alignment":"observation[t] -> action[t+1]"},indent=2))
print("DONE",len(counts),sum(counts),flush=True)

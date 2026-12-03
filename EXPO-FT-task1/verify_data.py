import os,json
from pathlib import Path
import h5py,numpy as np
D=Path('/root/disk/Residual-RL/EXPO-FT-libero90-task1')
os.environ['HF_LEROBOT_HOME']=str(D/'data/hf_lerobot')
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
ds=LeRobotDataset('local/libero90_task1')
with h5py.File(D/'data/raw/task1.hdf5','r') as f:
 for idx,ep,t in [(0,0,0),(1,0,1),(195,0,195),(196,1,0)]:
  x=ds[idx]; d=f['data'][f'demo_{ep}']
  for field,key in [('image','agentview_rgb'),('wrist_image','eye_in_hand_rgb')]:
   a=(x[field].numpy().transpose(1,2,0)*255).round().astype(np.uint8)
   assert np.array_equal(a,d['obs'][key][t][::-1,::-1]),(idx,field)
  assert np.allclose(x['actions'].numpy(),d['actions'][t+1])
  assert np.allclose(x['state'].numpy(),np.r_[d['obs/ee_states'][t],d['obs/gripper_states'][t]])
print('PASS exact pixels for both cameras, state, action alignment and episode boundary',flush=True)


import sys
import numpy as np
sys.path[:0]=['/root/disk/Residual-RL','/root/disk/Residual-RL/EXPO-FT-libero90-task1']
from pld.envs import LiberoTaskEnv,rl_view,LIBERO_DUMMY_ACTION
from libero_adapter import to_openpi,to_libero_action
env=LiberoTaskEnv('libero_90',1,128,400,0)
try:
    obs=env.reset(0,seed=0)
    x=to_openpi(obs,env.language)
    im,state=rl_view(obs,128)
    assert np.array_equal(x['observation/image'],im[0])
    assert np.array_equal(x['observation/wrist_image'],im[1])
    assert np.allclose(x['observation/state'],state)
    _,reward,terminated,truncated,info=env.step(to_libero_action(LIBERO_DUMMY_ACTION))
    assert reward in (0.0,1.0) and 'is_success' in info
    print('PASS task',env.task_name,'instruction',env.language,'images',im.shape,'state',state.shape,'action',(7,),'reward',reward,'success',info['is_success'],flush=True)
finally: env.close()


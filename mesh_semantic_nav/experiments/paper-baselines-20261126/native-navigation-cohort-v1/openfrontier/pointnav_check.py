"""Strictly extract the author's pretrained policy and run one unexecuted waypoint action per dataset."""
from pathlib import Path
import os,sys
import torch
import habitat
import numpy as np
from cohort_io import HERE, keys, reset, scene_env, store
from inference_imports import load_baselines
R = Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier")
os.chdir(R/"OpenFrontier-main")
sys.path.insert(0,str(R/"OpenFrontier-main"))
load_baselines()
from vlfm.policy.utils.pointnav_policy import WrappedPointNavResNetPolicy
from vlfm.obs_transformers.utils import image_resize

agent=WrappedPointNavResNetPolicy(str(R/"assets/pointnav_weights.pth"),device="cpu")
agent.policy.eval()
rows=[]
for data in ("mp3d","hssd"):
    scene, ids = next(iter(keys(data,"pilot").items()))
    cfg, ds = scene_env(data,scene,ids[:1],0)
    with habitat.Env(config=cfg, dataset=ds) as env:
        key,obs=reset(env,ds.episodes[0],scene)
        agent.reset()
        depth=torch.from_numpy(obs["depth"]).float().unsqueeze(0).clamp(0,3.5)/3.5
        depth=image_resize(depth,(224,224), channels_last=True, interpolation_mode="area")
        # Fixed policy-only diagnostic target; independent of the official target and never executed.
        waypoint=torch.tensor([[1.0,0.0]], dtype=torch.float32)
        with torch.inference_mode():
            action=agent.act({"depth":depth,"pointgoal_with_gps_compass":waypoint},
                             torch.zeros((1,1),dtype=torch.bool),deterministic=True)
        action=int(action.item())
        assert 0<=action<4
        rows.append({"data":data,"key":key,"diagnostic_polar_waypoint":[1.,0.],
                     "action_id":action,"executed":False})
        store(HERE/"pointnav-sensor-check.json",{"records":rows,"completed_policy_runs":0})
        print(rows[-1],flush=True)

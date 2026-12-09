"""ThreeDiff weight transfer with disclosed mesh-based STOP and no oracle fallback.

This is a Habitat transfer experiment, not a reproduction of the published iGibson metrics.
"""
import ast, json, math, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
E = Path('/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126')
FLO = E/'known-mesh-external-v1'
sys.path[:0] = [str(FLO/'sources/FloVerse'), str(FLO/'sources/OpenAI-CLIP'),
               str(FLO/'sources/diffusion_policy'), str(ROOT/'deps')]
sys.path.extend([str(FLO/'deps/portable'), str(FLO/'deps/flo')])
import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf
import torchvision.transforms as T
import clip
from clip.model import build_model
from model import Planner, Refiner
from distmap import euclidean_signed_transform
from utils import traj_to_grid
import torch.nn.functional as F
from native2026_common import inputs, habitat, read_write, reset, save, camera_mask, verify_protocol, DATASET
from habitat_sim.utils.common import quat_rotate_vector
from habitat.config.default_structured_configs import HabitatSimRGBSensorConfig, HabitatSimDepthSensorConfig

torch.set_num_threads(2)
device = torch.device('cuda:0')
config = OmegaConf.load(FLO/'sources/FloVerse/config/floverse.yaml')
config.camera_intrinsics.camera_fx = config.camera_intrinsics.camera_fy = 128.
config.camera_intrinsics.camera_cx = config.camera_intrinsics.camera_cy = 127.5
def weights(name):
    state = torch.load(FLO/'weights'/(name+'.pth'), map_location='cpu', weights_only=True, mmap=True)
    return {k.removeprefix('module.'):v for k,v in state.items()}
state = weights('planner')
clip_state = {k.removeprefix('clip_encoder.'):v for k,v in state.items() if k.startswith('clip_encoder.')}
assert 'visual.conv1.weight' in clip_state
clip.load = lambda name: (build_model(dict(clip_state)).float().eval(), None)
planner = Planner(config)
planner.load_state_dict(state, strict=True)
planner = planner.float().eval().to(device)
refiner = Refiner(config)
refiner.load_state_dict(weights('refiner'), strict=True)
refiner = refiner.float().eval().to(device)
del state, clip_state
to_tensor = T.ToTensor()
# Reuse the released planner/refiner safety choice without importing iGibson.
helper_source=FLO/'sources/FloVerse/eval/common.py'
helper_tree=ast.parse(helper_source.read_text())
helper_nodes=[n for n in helper_tree.body if isinstance(n,ast.FunctionDef) and n.name=='choose_safer_actions']
assert len(helper_nodes)==1
exec(compile(ast.Module(body=helper_nodes,type_ignores=[]),str(helper_source),'exec'))

def tensor_images(obs):
    rgb = to_tensor(Image.fromarray(obs['rgb'][...,:3]).resize((96,96), Image.Resampling.LANCZOS)).to(device)
    z = np.asarray(obs['depth']).squeeze()
    yy,xx = np.indices(z.shape)
    radial = z*np.sqrt(1+((xx-127.5)/128)**2+((yy-127.5)/128)**2)
    raw = (np.clip(radial,0,10)*25.5).astype('u1')
    depth = to_tensor(Image.fromarray(raw).resize((96,96), Image.Resampling.NEAREST)).to(device)
    return rgb,depth,torch.as_tensor(raw, device=device).float()[None,None]

def axes(state):
    return (quat_rotate_vector(state.rotation,np.array([0.,0.,-1.])),
            quat_rotate_vector(state.rotation,np.array([-1.,0.,0.])))

scene = sys.argv[1]
control = 'control' in sys.argv[2:]
if not control:
    verify_protocol('threediff_mesh_stop')
dataset,cfg,maps,cam,(rays,vertices,faces) = inputs(scene,control)
entities = json.loads((maps/(scene+'.json')).read_bytes())['entities']
bounds = {}
for row in entities:
    oid = int(row['node_id'])
    ids = np.flatnonzero(rays.owners == oid)
    if len(ids):
        points = vertices[faces[ids]].reshape(-1,3)
        bounds[oid] = (points.min(0),points.max(0))
with read_write(cfg):
    cfg.habitat.simulator.agents.main_agent.sim_sensors = {
        'rgb_sensor':HabitatSimRGBSensorConfig(width=256,height=256,hfov=90,position=[0,float(cam[0]),0]),
        'depth_sensor':HabitatSimDepthSensorConfig(width=256,height=256,hfov=90,position=[0,float(cam[0]),0],
                                                   min_depth=0.,max_depth=10.,normalize_depth=False)}
    cfg.habitat.simulator.habitat_sim_v0.gpu_device_id = 0
turn = math.radians(cfg.habitat.simulator.turn_angle)
step = float(cfg.habitat.simulator.forward_step_size)
with habitat.Env(config=cfg,dataset=dataset) as env:
    for ep in dataset.episodes:
        dest=ROOT/('controls' if control else 'results')/'threediff_mesh_stop'/DATASET/scene/(ep.episode_id+'.json.gz')
        if dest.exists():continue
        obs,initial,seed = reset(env,ep)
        torch.manual_seed(seed);np.random.seed(seed)
        ids = [int(e['node_id']) for e in entities if e['category']==ep.object_category and int(e['node_id']) in bounds]
        st = env.sim.get_agent_state()
        history_pos = np.repeat(st.position[None],8,axis=0)
        rgb,depth,raw = tensor_images(obs)
        history_rgb = rgb[None,None].repeat(1,8,1,1,1)
        history_depth = depth[None,None].repeat(1,8,1,1,1)
        floor = env.sim.pathfinder.get_topdown_view(.1,float(st.position[1])).astype('u1')*255
        floor_tensor = to_tensor(Image.fromarray(floor).resize((96,96),Image.Resampling.BILINEAR))[None].to(device)
        actions=[];positions=[st.position.tolist()];plans=[];collisions=0;reason='step_limit';begin=time.monotonic()
        def emit(action):
            global obs,rgb,depth,raw,history_pos,history_rgb,history_depth
            before=env.sim.get_agent_state().position.copy()
            oldrgb,olddepth=rgb,depth
            obs=env.step(action)
            actions.append(action);positions.append(env.sim.get_agent_state().position.tolist())
            history_rgb=torch.cat([history_rgb[:,1:],oldrgb[None,None]],dim=1)
            history_depth=torch.cat([history_depth[:,1:],olddepth[None,None]],dim=1)
            history_pos=np.concatenate([history_pos[1:],before[None]],axis=0)
            rgb,depth,raw=tensor_images(obs)
        while not env.episode_over:
            state=env.sim.get_agent_state()
            near=[]
            for oid in ids:
                lo,hi=bounds[oid]
                delta=np.maximum(lo-state.position,0)+np.minimum(hi-state.position,0)
                if np.linalg.norm(delta[[0,2]])<=1. and lo[1]-1.5<=state.position[1]<=hi[1]+.3:
                    near.append(oid)
            if near and camera_mask(rays,state.sensor_states['rgb'],90,256,256,near).any():
                reason='mesh_distance_1m_visible_target';emit(0);break
            if collisions>=15:
                reason='15_blocked_chunks';emit(0);break
            forward,left=axes(state)
            delta=history_pos-state.position
            history_pose=torch.as_tensor(np.stack([delta@forward,delta@left],axis=-1),dtype=torch.float32,device=device)[None]
            with torch.inference_mode():
                prediction=planner.inference(history_rgb,history_depth,history_pose,floor_tensor,None,None,[ep.object_category])
                refined=refiner.inference(prediction,raw)
                selected=choose_safer_actions(refiner,prediction,refined,raw,9)
            local=selected[0,:9].detach().cpu().numpy()
            assert np.isfinite(local).all() and local.shape==(9,2)
            goals=state.position[None]+local[:,:1]*forward+local[:,1:]*left
            plans.append({'step':len(actions),'local_waypoints':local.tolist(),'position':state.position.tolist()})
            before_count=len(actions);blocked=False
            for goal in goals:
                for _ in range(24):
                    current=env.sim.get_agent_state();delta=goal-current.position
                    if np.linalg.norm(delta[[0,2]])<step/2:break
                    direction,_=axes(current)
                    angle=math.atan2(delta[2],delta[0])-math.atan2(direction[2],direction[0])
                    angle=math.atan2(math.sin(angle),math.cos(angle))
                    action=3 if angle>0 else 2
                    if abs(angle)<=turn/2+1e-5:action=1
                    previous=current.position.copy();emit(action)
                    if env.episode_over:break
                    if action==1 and np.linalg.norm(env.sim.get_agent_state().position-previous)<.01:
                        blocked=True;break
                if env.episode_over or blocked:break
            if blocked or len(actions)==before_count:
                collisions+=1
                if not env.episode_over:emit(2)
        save(env,ep,initial,actions,positions,'threediff_mesh_stop',scene,control,
             dict(seconds=time.monotonic()-begin,plans=plans,reason=reason,
                  transfer='official planner/refiner weights; repeated-start history; NavMesh floorplan; 1m mesh-distance visible-target STOP; no oracle collision fallback'))

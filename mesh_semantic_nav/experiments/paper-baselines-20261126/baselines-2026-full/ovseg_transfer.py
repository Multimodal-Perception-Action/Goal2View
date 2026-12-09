"""OVSegDT policy/checkpoint transfer with target masks from the shared annotated mesh."""
import ast, hashlib, json, os, pickle, sys, time
from typing import Tuple
from pathlib import Path
ROOT=Path(__file__).resolve().parent
import ovseg_preflight as bootstrap
import numpy as np
import torch
import timm
from gym import spaces
from omegaconf import OmegaConf, open_dict
from native2026_common import inputs, habitat, read_write, reset, save, camera_mask, verify_protocol, DATASET
from habitat.config.default_structured_configs import HabitatSimRGBSensorConfig

# Execute the exact released observation-resize function (area RGB, nearest masks).
resize_source=ROOT/'sources/OVSegDT/ovon/obs_transformers/resize.py'
resize_nodes=[n for n in ast.parse(resize_source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='image_resize']
assert len(resize_nodes)==1
resize_globals={'torch':torch,'Tensor':torch.Tensor,'Tuple':Tuple}
exec(compile(ast.Module(body=resize_nodes,type_ignores=[]),str(resize_source),'exec'),resize_globals)
image_resize=resize_globals['image_resize']

torch.set_num_threads(2)
device=torch.device('cuda:0')
checkpoint=torch.load(ROOT/'weights/ovsegdt-ckpt.5.pth',map_location='cpu',weights_only=False)
model_cfg=checkpoint['config']
OmegaConf.set_readonly(model_cfg,False)
with open_dict(model_cfg.habitat_baselines.rl.policy):
    model_cfg.habitat_baselines.rl.policy.segmentation_source='gt'
    model_cfg.habitat_baselines.rl.policy.segm_loss_enabled=False
obs_space=spaces.Dict({'rgb':spaces.Box(0,255,shape=(224,224,3),dtype=np.uint8),
                      'semantic':spaces.Box(0,1,shape=(224,224,1),dtype=np.float32),
                      'clip_objectgoal':spaces.Box(-np.inf,np.inf,shape=(768,),dtype=np.float32),
                      'step_id':spaces.Box(0,500,shape=(1,),dtype=np.int64)})
original_create=timm.create_model
def create_no_download(*args,**kwargs):
    kwargs['pretrained']=False
    return original_create(*args,**kwargs)
timm.create_model=create_no_download
policy=bootstrap.OVONTransformerPolicy.from_config(model_cfg,obs_space,spaces.Discrete(6))
timm.create_model=original_create
state={k.removeprefix('actor_critic.'):v for k,v in checkpoint['state_dict'].items() if k.startswith('actor_critic.')}
assert len(state)==len(checkpoint['state_dict'])
# Bypass the repository's permissive override and verify every parameter/buffer.
torch.nn.Module.load_state_dict(policy,state,strict=True)
policy=policy.to(device).eval()
print('ALL_POLICY_WEIGHTS_LOADED_STRICTLY',len(state),flush=True)
del state, checkpoint
with (ROOT/'text_embeddings_full.pkl').open('rb') as f:cache=pickle.load(f)

scene=sys.argv[1];control='control' in sys.argv[2:]
if not control:verify_protocol('ovsegdt_gt_mask')
dataset,cfg,maps,cam,(rays,vertices,faces)=inputs(scene,control)
entities=json.loads((maps/(scene+'.json')).read_bytes())['entities']
with read_write(cfg):
    cfg.habitat.simulator.type='Sim-v0'
    cfg.habitat.simulator.agents.main_agent.sim_sensors={
      'rgb_sensor':HabitatSimRGBSensorConfig(width=360,height=640,hfov=42,position=[0,1.31,0])}
    cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=0
if control:(ROOT/'controls/ovseg-config.yaml').write_text(OmegaConf.to_yaml(cfg))
with habitat.Env(config=cfg,dataset=dataset) as env:
    for ep in dataset.episodes:
        dest=ROOT/('controls' if control else 'results')/'ovsegdt_gt_mask'/DATASET/scene/(ep.episode_id+'.json.gz')
        if dest.exists():continue
        obs,initial,seed=reset(env,ep)
        torch.manual_seed(seed);np.random.seed(seed)
        target_ids=[int(e['node_id']) for e in entities if e['category']==ep.object_category]
        assert ep.object_category in cache
        text=torch.as_tensor(cache[ep.object_category],device=device).float()[None]
        hidden=torch.zeros((1,*policy.net.state_encoder._expected_cache_shape),device=device)
        prev=torch.zeros((1,1),dtype=torch.long,device=device)
        prev_masks=torch.zeros((1,128),device=device)
        masks=torch.zeros((1,1),dtype=torch.bool,device=device)
        actions=[];positions=[env.sim.get_agent_state().position.tolist()];logs=[];begin=time.monotonic()
        while not env.episode_over:
            step_id=len(actions)
            pose=env.sim.get_agent_state().sensor_states['rgb']
            mask=camera_mask(rays,pose,42,640,360,target_ids)
            rgb=torch.as_tensor(obs['rgb'][...,:3],device=device)[None]
            rgb=image_resize(rgb,(224,224),channels_last=True,interpolation_mode='area')
            semantic=torch.as_tensor(mask.astype('f4'),device=device)[None,:,:,None]
            semantic=image_resize(semantic,(224,224),channels_last=True,interpolation_mode='nearest')
            observations={'rgb':rgb,'semantic':semantic,'clip_objectgoal':text,
                          'step_id':torch.tensor([[step_id]],dtype=torch.long,device=device)}
            with torch.inference_mode():
                value,act,logp,hidden,prev_masks=policy.act(observations,hidden,prev,prev_masks,masks,deterministic=False)
            action=int(act.item());assert 0<=action<6 and torch.isfinite(logp).all()
            obs=env.step(action)
            actions.append(action);positions.append(env.sim.get_agent_state().position.tolist())
            logs.append({'step':step_id,'action':action,'log_probability':float(logp.item()),
                         'target_mask_pixels':int(mask.sum())})
            prev=act;masks.fill_(True)
        save(env,ep,initial,actions,positions,'ovsegdt_gt_mask',scene,control,
             dict(seconds=time.monotonic()-begin,policy_steps=logs,
                  transfer='released OVSegDT checkpoint and LLaMA code; native camera and sampled six-action policy; target mask from shared annotated mesh; no oracle goal viewpoints'))

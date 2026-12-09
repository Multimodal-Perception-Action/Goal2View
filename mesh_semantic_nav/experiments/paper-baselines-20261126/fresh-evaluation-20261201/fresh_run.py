import os,sys,json,gzip,hashlib,math,time,importlib.util
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;E=Path(os.environ['E']);SNAP=ROOT/'frozen-method'
sys.path[:0]=[str(SNAP),str(E/'final-stop-height-v1'),str(E/'instance-observability-v1'),str(E/'visible-stop-147-independent-v1'),str(E/'observability-recovery-factor-v1')]
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
final=module('fresh_frozen_policy',SNAP/'run.py')
surface_mod=module('fresh_frozen_surface',SNAP/'surface.py')
adapter=module('fresh_inputs',E/'paper-fairness-holdout-v1/independent_input.py');adapter.ROOT=ROOT
from context147 import habitat,reset,finite
def rollout(env,ep,surface):
 key=ep.scene_id+'/'+ep.episode_id
 env.current_episode=ep;env.seed(int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%(2**31-1));env.reset()
 initial=finite(env.get_metrics()['distance_to_goal']);start=env.sim.get_agent_state().position.copy()
 actor=final.Policy(env.sim,surface,ep.object_category,'no_stop_check',start[1],.5)
 positions=[start.tolist()];actions=[];t=time.monotonic()
 while not env.episode_over:
  action=actor.act().lower();env.step(action);actions.append(action);positions.append(env.sim.get_agent_state().position.tolist())
 metrics=env.get_metrics();hit=int(metrics['success']);distance=finite(metrics['distance_to_goal']);length=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
 spl=finite(metrics['spl']) if initial is not None and initial>0 else None
 assert hit==int(actions[-1]=='stop' and distance is not None and distance<.1)
 assert len(actions)<=500 and (spl is None or abs(spl-hit*initial/max(initial,length))<1e-4)
 return dict(scene=ep.scene_id,episode=ep.episode_id,category=ep.object_category,initial=initial,success=hit,spl=spl,final=distance,length=length,actions=actions,positions=positions,plans=actor.trace,events=actor.events,reason=actor.stop_reason,below_gate=actor.below_gate,seconds=time.monotonic()-t)
if sys.argv[1]=='validate':
 from context147 import geometry
 scene='102343992';data,cfg,params=geometry('hssd',scene,['0'])
 with habitat.Env(config=cfg,dataset=data) as env:
  surface=surface_mod.Surface(env.sim.pathfinder,*params);rec=rollout(env,data.episodes[0],surface)
 old=json.loads(gzip.decompress((E/'final-stop-height-v1/runs/no_stop_check/hssd'/scene/'0.json.gz').read_bytes()))
 assert rec['actions']==old['actions'] and np.array_equal(rec['positions'],old['positions'])
 assert rec['success']==old['success'] and abs(rec['spl']-old['spl'])<1e-8
 (ROOT/'control-replay-passed.json').write_text(json.dumps({'scene':scene,'episode':'0','actions_equal':True,'positions_equal':True,'success':rec['success'],'spl':rec['spl']}))
 print('CONTROL_REPLAY_PASSED',flush=True)
else:
 import fcntl
 scene_lock=(ROOT/('run-'+sys.argv[1]+'.lock')).open('a');fcntl.flock(scene_lock,fcntl.LOCK_EX)
 assert (ROOT/'control-replay-passed.json').exists()
 scene=sys.argv[1];manifest=json.loads((ROOT/'fresh-frozen.json').read_text());ids=manifest['tasks'][scene]
 dest=ROOT/'runs'/scene;dest.mkdir(parents=True,exist_ok=True)
 todo=[i for i in ids if not (dest/(i+'.json.gz')).exists()]
 if not todo:sys.exit(0)
 ds,cfg,maps,camera,(rays,vertices,faces)=adapter.inputs('hssd-holdout',scene,todo)
 with habitat.Env(config=cfg,dataset=ds) as env:
  c=cfg.habitat.simulator;surface=surface_mod.Surface(env.sim.pathfinder,maps,scene,rays,camera,c.forward_step_size,np.deg2rad(c.turn_angle),ROOT/'candidate-cache')
  for ep in ds.episodes:
   rec=rollout(env,ep,surface);rec['manifest_sha256']=hashlib.sha256((ROOT/'fresh-frozen.json').read_bytes()).hexdigest();rec['method']='frozen_no_stop_check'
   path=dest/(ep.episode_id+'.json.gz');tmp=path.with_suffix('.tmp');tmp.write_bytes(gzip.compress(json.dumps(rec,allow_nan=False).encode()));tmp.replace(path)
   print(scene,ep.episode_id,rec['success'],rec['spl'],flush=True)

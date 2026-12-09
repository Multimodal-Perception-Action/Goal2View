import os,sys,json,gzip,math,time,hashlib,importlib.util,fcntl
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'baselines';OUT.mkdir(exist_ok=True)
E=Path(os.environ['E'])
sys.path[:0]=[str(E/x) for x in ['independent-category-nav-v1','independent-mapg-bim-hov-v1','pool-planner-cross-v1','external-expert-stance-v1','known-mesh-external-v1','mp3d-multifloor-v1']]
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
cat=module('original_category_run',E/'independent-category-nav-v1/run.py')
ind=module('original_independent_run',E/'independent-mapg-bim-hov-v1/run.py')
import station,route_run
from common import atomic,seed,validate_run
from run_scene import habitat,inputs,Surface
adapter=module('fresh_baseline_input',E/'paper-fairness-holdout-v1/independent_input.py');adapter.ROOT=ROOT
METHODS=['mapg','partnr','mt_eqa','ok_robot','hovsg','bim','habitat_snap']
manifest=json.loads((ROOT/'fresh-frozen.json').read_bytes())
digest=hashlib.sha256((ROOT/'fresh-frozen.json').read_bytes()).hexdigest()
def archive_sources():
 paths={Path(__file__).resolve()}
 for m in list(sys.modules.values()):
  p=getattr(m,'__file__',None)
  if p and str(p).startswith(str(E)) and str(p).endswith('.py'):paths.add(Path(p))
 hashes={}
 for p in paths:
  rel=str(p.relative_to(E)) if p.is_relative_to(E) else p.name
  b=p.read_bytes();hashes[rel]=hashlib.sha256(b).hexdigest();dst=OUT/'source'/rel
  if dst.exists():assert dst.read_bytes()==b,rel
  else:atomic(dst,b)
 return hashes
def run(method,scene,control=False):
 dest=OUT/('controls' if control else 'episodes')/method/scene;dest.mkdir(parents=True,exist_ok=True)
 lock=(dest/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
 if control:
  ids=['0'];data,cfg,maps,cam,geom=inputs('hssd',scene,ids);dsname='hssd'
 else:
  assert (OUT/'controls-passed.json').is_file()
  ids=[i for i in manifest['tasks'][scene] if not (dest/(i+'.json.gz')).exists()]
  if not ids:return
  data,cfg,maps,cam,geom=adapter.inputs('hssd-holdout',scene,ids);dsname='hssd-holdout'
 turn=math.radians(cfg.habitat.simulator.turn_angle)
 if not control:
  station.ROOT=OUT/'station-cache';station.E=OUT/'runtime'
  route_run.ROOT=station.E/'pool-planner-cross-v1'
 source_hashes=archive_sources()
 with habitat.Env(config=cfg,dataset=data) as env:
  expert=None
  for ep in data.episodes:
   key=scene+'/'+ep.episode_id;env.current_episode=ep;env.seed(seed(key));env.reset()
   start=env.sim.get_agent_state().position.copy();initial=cat.finite(env.get_metrics()['distance_to_goal'])
   assert np.allclose(start,ep.start_position,atol=1e-5)
   t=time.monotonic()
   if expert is None:
    if method in ('mapg','bim','hovsg'):
     if method=='hovsg' and not control:
      sim=cfg.habitat.simulator
      surf=Surface(env.sim.pathfinder,maps,scene,geom[0],cam,sim.forward_step_size,turn,OUT/'surface-cache'/dsname)
      route_run.LayeredSkeleton(surf)
     expert=station.Station(method,dsname,scene,env.sim.pathfinder,maps,cam,geom)
    else:expert=cat.Experts(E/'independent-category-nav-v1' if control else OUT/'expert-cache',dsname,scene,env.sim.pathfinder,maps,cam,geom)
   if method in ('mapg','bim','hovsg'):
    goal,offers=expert.select(ep.object_category,start);rec=ind.execute(env,expert,goal,turn)
   else:
    goal,offers=expert.select(method,ep.object_category,start);rec=cat.run_episode(env,goal,method,turn)
   validate_run(rec,initial)
   assert len(offers)==len(expert.categories.get(ep.object_category,()))
   if initial is None or initial<=0:rec['spl']=None
   rec.update(scene=scene,episode=ep.episode_id,key=key,category=ep.object_category,method=method,initial=initial,start=start.tolist(),goal=goal,offers=offers,seconds=time.monotonic()-t,manifest_sha256=digest,source_hashes=source_hashes)
   if control:
    oldpath=E/('independent-mapg-bim-hov-v1' if method in ('mapg','bim','hovsg') else 'independent-category-nav-v1')/'episodes'/method/'hssd'/scene/(ep.episode_id+'.json.gz')
    old=json.loads(gzip.decompress(oldpath.read_bytes()))
    assert rec['actions']==old['actions'] and np.array_equal(rec['positions'],old['positions']),(method,'trajectory mismatch')
    assert rec['success']==old['success'] and abs(rec['spl']-old['spl'])<1e-8
    rec['control_passed']=True
   else:
    ours=json.loads(gzip.decompress((ROOT/'runs'/scene/(ep.episode_id+'.json.gz')).read_bytes()))
    assert ours['category']==rec['category'] and np.allclose(ours['positions'][0],start,atol=1e-5)
    assert abs(ours['initial']-initial)<1e-5
   atomic(dest/(ep.episode_id+'.json.gz'),gzip.compress(json.dumps(rec,allow_nan=False).encode()))
   print(method,scene,ep.episode_id,rec['success'],rec['spl'],flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],len(sys.argv)>3 and sys.argv[3]=='control')

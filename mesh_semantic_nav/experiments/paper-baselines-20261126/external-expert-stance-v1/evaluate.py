import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
E=ROOT.parent
sys.path.insert(0,str(E/'near-route-stance-v1'))
from paths_run import read_record,store_record,stored,manifest,validate_run
from evaluate_stance import inputs,reset,habitat,finite,execute_new
from common import seed
from pool_run import reference_mask
from authors import ViewExpert,partnr

def path(ds, method, key):
    return ROOT/'episodes'/method/ds/(key+'.json.gz')

def run(dsname,scene,phase,methods):
    ids=[i for i in manifest(dsname)[phase][scene] if any(not path(dsname,m,scene+'/'+i).exists() for m in methods)]
    if not ids:return
    ds,cfg,maps,cam,(rays,verts,faces)=inputs(dsname,scene,ids)
    simcfg=cfg.habitat.simulator
    order=np.argsort(rays.owners,kind='stable')
    owners,counts=np.unique(rays.owners[order],return_counts=True)
    groups=dict(zip(owners,np.split(order,np.cumsum(counts)[:-1])))
    expert=ViewExpert(rays)
    fixed=json.loads((E/'pool-planner-cross-v1/frozen'/(dsname+'-instances.json')).read_text())
    bounds={}
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            key=scene+'/'+ep.episode_id
            raw=read_record(dsname,key)
            assert raw['category']==ep.object_category and raw['instance']==fixed[key]
            oid=fixed[key]
            if oid is not None and oid not in bounds:
                tri=verts[faces[groups[oid]]].reshape(-1,3)
                bounds[oid]=(tri.min(0),tri.max(0))
            for method in methods:
                outfile=path(dsname,method,key)
                if outfile.exists():continue
                reset(env,ep,key)
                sd=seed(key)
                np.random.seed(sd);random.seed(sd)
                pf=env.sim.pathfinder;pf.seed(sd)
                start=env.sim.get_agent_state().position.copy()
                assert np.linalg.norm(start-raw['start'])<.001
                t0=time.perf_counter()
                goal=None;center=None;index=None;detail={}
                entry=raw['pools']['wide']
                pts=np.ascontiguousarray(entry['points'],dtype='f4').reshape(-1,3)
                digest=hashlib.sha256(pts.tobytes()).hexdigest()
                assert digest==entry['digest']
                if oid is not None:
                    lo,hi=bounds[oid]
                    center=(lo+hi)/2
                    if method=='partnr':
                        goal,detail=partnr(pf,start,rays,oid,lo,hi)
                    elif method=='mteqa':
                        index,detail=expert.choose(pts,oid,lo,hi,cam[1],cam[2])
                        goal=None if index is None else pts[index]
                    elif method=='visibility':
                        index=entry['methods']['visibility']['index']
                        goal=None if index is None else pts[index]
                select_time=time.perf_counter()-t0
                initial=finite(env.get_metrics()['distance_to_goal'])
                assert initial==raw['initial']
                exe=execute_new(env,goal,center,simcfg.forward_step_size,math.radians(simcfg.turn_angle))
                validate_run(exe,initial)
                refs=np.asarray([v.agent_state.position for g in ep.goals for v in g.view_points],dtype='f4')
                if method=='partnr':
                    queried=[v[1] for v in detail.get('tried',[]) if v[0] and v[1] is not None]
                    hit=reference_mask(pf,np.array(queried,'f4').reshape(-1,3),refs) if queried else []
                    accepted=bool(reference_mask(pf,np.asarray([goal],'f4'),refs)) if goal is not None else False
                    count=len(queried)
                    dg=None
                else:
                    hit=entry['official_indices']
                    accepted=index in hit
                    count=len(pts);dg=digest
                store_record(outfile,dict(key=key,instance=oid,category=ep.object_category,initial=initial,
                    start=start.tolist(),method=method,candidate_count=count,candidate_digest=dg,
                    available=bool(hit),selected=bool(accepted),index=index,detail=detail,
                    selection_seconds=select_time,run=exe))
                print(dsname, key, method,exe['success'],len(exe['actions']),fixture_summary(method,detail),flush=True)

def fixture_summary(method,detail):
    if method=='partnr':return detail.get('ray_counts',{})
    return max(detail.get('scores',[]) or [None])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset');p.add_argument('scene');p.add_argument('phase')
    p.add_argument('methods',nargs='+',choices=('mteqa','partnr','visibility'))
    a=p.parse_args()
    from scene_guard import locked
    with locked('original',a.dataset,a.scene):run(a.dataset,a.scene,a.phase,a.methods)


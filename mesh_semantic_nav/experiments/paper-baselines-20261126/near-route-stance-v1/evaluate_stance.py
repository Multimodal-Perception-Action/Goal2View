import math
import numpy as np
import sys
from paths_run import *
from runtime import reset, habitat, finite
from evaluate_new import execute_new
from replay_gate import candidate_input, visibility, baseline, inputs
from stance import Stance


def run(dsname,scene,phase):
    ids=[i for i in jobs(dsname,phase)[scene] if not record(dsname,scene+"/"+i).exists()]
    if not ids:return
    ds,cfg,maps,cam,(rays,v,f)=inputs(dsname,scene,ids)
    simcfg=cfg.habitat.simulator
    order=np.argsort(rays.owners,kind="stable")
    owners,counts=np.unique(rays.owners[order],return_counts=True)
    groups=dict(zip(owners,np.split(order,np.cumsum(counts)[:-1])))
    centers={}
    with habitat.Env(config=cfg,dataset=ds) as env:
        ranking=None
        for ep in ds.episodes:
            key=scene+"/"+ep.episode_id
            raw=read_record(dsname,key)
            entry,pts=candidate_input(raw)
            reset(env,ep,key)
            start=env.sim.get_agent_state().position.copy()
            pf=env.sim.pathfinder
            assert np.linalg.norm(start-raw["start"])<.001
            if ranking is None:ranking=Stance(pf,rays,cam,maps,scene,simcfg.forward_step_size)
            oid=raw["instance"]
            if len(pts):
                vis=visibility(rays,cam,pts,oid)
                recovered,cut,allowed=baseline(pf,start,pts,vis)
            else:
                recovered,cut,allowed=None,0.,[]
            assert recovered==entry["methods"]["visibility"]["index"], (key,"baseline_replay")
            picked,detail=ranking.choose(start,pts,oid,cut,allowed,recovered)
            goal=pts[picked] if picked is not None else None
            if goal is not None and oid not in centers:
                tri=v[f[groups[oid]]].reshape(-1,3)
                centers[oid]=(tri.min(0)+tri.max(0))/2
            initial=finite(env.get_metrics()["distance_to_goal"])
            assert initial==raw["initial"]
            result=execute_new(env,goal,centers.get(oid),simcfg.forward_step_size,math.radians(simcfg.turn_angle))
            validate_run(result,initial)
            if picked==recovered:
                old=stored(REPAIR/"repair"/dsname/(key+".json.gz"))["methods"]["visibility"]
                assert old["success"]==result["success"] and old["actions"]==result["actions"]
                assert np.allclose(old["positions"],result["positions"],rtol=0,atol=.001)
            # Evaluation labels are read only after the action trajectory is closed.
            label=stored(BASE/"pools-exact"/"labels"/dsname/(key+".json.gz"))["pools"]["dual"]
            assert label["digest"]==entry["digest"]
            row=dict(key=key,instance=oid,category=ep.object_category,initial=initial,picked=picked,original=recovered,
                     digest=entry["digest"],selected=picked in label["indices"],available=bool(label["indices"]),
                     mapg_pick=entry["methods"]["mapg"]["index"],candidate_count=len(pts),cutoff=cut,detail=detail,run=result)
            store_record(record(dsname,key),row)
            print(key,picked,recovered,result["success"],flush=True)


if __name__=="__main__":run(*sys.argv[1:])


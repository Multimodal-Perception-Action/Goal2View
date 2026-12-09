"""Evaluate conditional near-route reranking in the frozen Habitat environments."""
import math
import sys
import numpy as np
from paths_case import ALWAYS, BASE, REPAIR, jobs, read_record, record, stored, store_record, validate_run
from gate import should_rerank
from evaluate_stance import candidate_input, visibility, baseline, inputs, reset, habitat, finite, execute_new, Stance


def run(dsname, scene, phase):
    ids=[i for i in jobs(dsname,phase)[scene] if not record(dsname,scene+"/"+i).exists()]
    if not ids:
        return
    ds,cfg,maps,cam,(rays,vertices,faces)=inputs(dsname,scene,ids)
    simcfg=cfg.habitat.simulator
    order=np.argsort(rays.owners,kind="stable")
    owners,counts=np.unique(rays.owners[order],return_counts=True)
    face_groups=dict(zip(owners,np.split(order,np.cumsum(counts)[:-1])))
    centers={}
    ranking=None
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            key=scene+"/"+ep.episode_id
            raw=read_record(dsname,key)
            entry,pts=candidate_input(raw)
            reset(env,ep,key)
            start=env.sim.get_agent_state().position.copy()
            pf=env.sim.pathfinder
            if ranking is None:
                ranking=Stance(pf,rays,cam,maps,scene,simcfg.forward_step_size)
            assert np.linalg.norm(start-raw["start"])<.001
            oid=raw["instance"]
            original,support,cut=None,None,0.
            if len(pts):
                scores=visibility(rays,cam,pts,oid)
                original,cut,allowed=baseline(pf,start,pts,scores)
                if original is not None:
                    support=ranking.stability(oid,pts[original],cut)
            assert original==entry["methods"]["visibility"]["index"]
            trigger=should_rerank(support)
            chosen=original
            if trigger:
                chosen,details=ranking.choose(start,pts,oid,cut,allowed,original)
                assert details["old_support"]==support
            if chosen is not None and oid not in centers:
                tri=vertices[faces[face_groups[oid]]].reshape(-1,3)
                centers[oid]=(tri.min(0)+tri.max(0))/2
            initial=finite(env.get_metrics()["distance_to_goal"])
            assert initial==raw["initial"]
            goal=None if chosen is None else pts[chosen]
            run=execute_new(env,goal,centers.get(oid),simcfg.forward_step_size,math.radians(simcfg.turn_angle))
            validate_run(run,initial)
            # Independent post-execution check against the appropriate frozen trajectory.
            always=stored(ALWAYS/"episodes"/dsname/(key+".json.gz"))
            assert always["digest"]==entry["digest"] and always["original"]==original
            assert always["detail"]["old_support"]==support
            assert chosen==(always["picked"] if trigger else original)
            ref=(always["run"] if trigger else
                 stored(REPAIR/"repair"/dsname/(key+".json.gz"))["methods"]["visibility"])
            assert run["actions"]==ref["actions"] and run["success"]==ref["success"] and run["goal"]==ref["goal"]
            assert np.allclose(run["positions"],ref["positions"],rtol=0,atol=.001)
            lab=stored(BASE/"pools-exact"/"labels"/dsname/(key+".json.gz"))["pools"]["dual"]
            assert lab["digest"]==entry["digest"]
            out=dict(key=key,category=ep.object_category,instance=oid,initial=initial,digest=entry["digest"],
                     support=support,trigger=trigger,old_idx=original,always_idx=always["picked"],chosen=chosen,
                     selected=chosen in lab["indices"],run=run)
            store_record(record(dsname,key),out)
            print(key,trigger,chosen,run["success"],flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])


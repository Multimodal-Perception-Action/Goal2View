"""New selection reads only frozen geometry; all historical outcomes are checked after STOP."""
import math
import sys
import numpy as np
from context_run import *
from gate import should_rerank
from worth import worth_switching
from evaluate_stance import candidate_input, visibility, baseline, inputs, reset, habitat, finite, execute_new, Stance

def run(dsname,scene,phase):
    ids=[i for i in phase_jobs(dsname,phase)[scene] if not path(dsname,scene+"/"+i).exists()]
    if not ids: return
    ds,cfg,maps,cam,(rays,vertices,faces)=inputs(dsname,scene,ids)
    sim=cfg.habitat.simulator
    ordered=np.argsort(rays.owners,kind="stable")
    owners,counts=np.unique(rays.owners[ordered],return_counts=True)
    groups=dict(zip(owners,np.split(ordered,np.cumsum(counts)[:-1])))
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
            if ranking is None: ranking=Stance(pf,rays,cam,maps,scene,sim.forward_step_size)
            assert np.linalg.norm(start-raw["start"])<.001
            oid=raw["instance"]
            original=support=None
            if len(pts):
                scores=visibility(rays,cam,pts,oid)
                original,cut,allowed=baseline(pf,start,pts,scores)
                if original is not None: support=ranking.stability(oid,pts[original],cut)
            assert original==entry["methods"]["visibility"]["index"]
            proposal=chosen=original
            credit=cost=0.
            proposed_support=support
            if should_rerank(support):
                proposal,detail=ranking.choose(start,pts,oid,cut,allowed,original)
                assert detail["old_support"]==support
                proposed_support=detail["new_support"]
                cost=detail["extra_m"]
                accept,credit=worth_switching(support,proposed_support,cost,sim.forward_step_size)
                if accept: chosen=proposal
            if chosen is not None and oid not in centers:
                triangles=vertices[faces[groups[oid]]].reshape(-1,3)
                centers[oid]=(triangles.min(0)+triangles.max(0))/2
            initial=finite(env.get_metrics()["distance_to_goal"])
            assert initial==raw["initial"]
            result=execute_new(env,pts[chosen] if chosen is not None else None,centers.get(oid),
                               sim.forward_step_size,math.radians(sim.turn_angle))
            validate_run(result,initial)
            conditional=historical(dsname,key)
            assert conditional["digest"]==entry["digest"] and conditional["old_idx"]==original
            assert conditional["chosen"]==proposal and conditional["support"]==support
            ref=conditional["run"] if chosen==proposal else stored(REPAIR/"repair"/dsname/(key+".json.gz"))["methods"]["visibility"]
            assert ref["actions"]==result["actions"] and ref["success"]==result["success"] and result["goal"]==ref["goal"]
            assert np.allclose(ref["positions"],result["positions"],rtol=0,atol=.001)
            assert ref["spl"]==result["spl"] or math.isclose(ref["spl"],result["spl"],abs_tol=1e-5)
            store_record(path(dsname,key),dict(key=key,digest=entry["digest"],instance=oid,old=original,
                proposed=proposal,chosen=chosen,support=support,proposed_support=proposed_support,
                credit_m=credit,cost_m=cost,step_m=sim.forward_step_size,initial=initial,run=result))
            print(key,chosen,result["success"],flush=True)

if __name__=="__main__": run(*sys.argv[1:])


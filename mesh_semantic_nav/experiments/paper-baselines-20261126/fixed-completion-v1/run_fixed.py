"""Fixed-instance closed-loop execution. Candidate labels are accessed after all STOPs."""
import json
import math
import sys
import numpy as np
from fixed_paths import *
from run_scene import Surface, EndpointMap, habitat, habitat_sim, inputs, finite
from gate import should_rerank
from stance import Stance
from replay_gate import baseline
from evaluate_new import execute_new
from runtime import reset
sys.path.insert(0,str(SOURCE/"mapg_component"))
from score import engine

def pick(pf,start,pts,ids):
    if not len(ids):return None
    req=habitat_sim.MultiGoalShortestPath()
    req.requested_start=start
    req.requested_ends=pts[ids]
    return int(ids[req.closest_end_point_index]) if pf.find_path(req) else None

def raw_points(entry):
    pts=np.ascontiguousarray(entry["points"],dtype="f4").reshape(-1,3)
    assert sha(pts.tobytes())==entry["digest"]
    return pts

def mask_full(pf, pts, refs, cache):
    digest=sha(refs.tobytes())
    if digest not in cache:
        p=habitat_sim.MultiGoalShortestPath()
        p.requested_ends=refs
        cache[digest]=(p,{})
    p,known=cache[digest]
    indices=[]
    for j,xyz in enumerate(pts):
        key=xyz.tobytes()
        if key not in known:
            p.requested_start=xyz
            known[key]=bool(pf.find_path(p) and p.geodesic_distance<.1)
        if known[key]:indices.append(j)
    return indices

def run(dsname,scene,phase):
    ids=[i for i in manifest(dsname)[phase][scene] if not record(dsname,scene+"/"+i).exists()]
    if not ids:return
    ds,cfg,maps,cam,(rays,vertices,faces)=inputs(dsname,scene,ids)
    h=cfg.habitat.simulator; turn=math.radians(h.turn_angle)
    cache={}; pool=None
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            key=scene+"/"+ep.episode_id
            old=json.loads((SOURCE/"results"/dsname/(key+".json")).read_bytes())
            old_mapg=json.loads((SOURCE/"mapg_component/results"/dsname/(key+".json")).read_bytes())
            cross=stored(CROSS/"pools/episodes"/dsname/(key+".json.gz"))
            assert old["key"]==old_mapg["key"]==cross["key"]==key
            oid=old["instance"]; assert old_mapg["instance"]==cross["instance"]==oid
            reset(env,ep,key)
            initial=finite(env.get_metrics()["distance_to_goal"])
            assert initial==old["initial"]==old_mapg["initial"]==cross["initial"]
            start=env.sim.get_agent_state().position.copy()
            assert np.linalg.norm(start-cross["start"])<.001
            pf=env.sim.pathfinder
            if pool is None:
                surf=Surface(pf,maps,scene,rays,cam,h.forward_step_size,turn,ROOT/"cache"/dsname)
                pool=EndpointMap(surf,vertices,faces,int(sha(scene.encode())[:8],16))
                stance=Stance(pf,rays,cam,maps,scene,h.forward_step_size)
            scores={m:None for m in ("ok_robot","bim_view","mapg","visibility","conditional")}
            w=np.empty((0,3),"f4"); orig_support=None
            if oid is not None:
                if oid not in pool.groups: pool.groups[oid]=pool.build(oid)
                island=pf.get_island(start)
                w,ok,bim,vis=pool.groups[oid][island]
                dimensions=np.ptp(vertices[faces[pool.faces[oid]]].reshape(-1,3),axis=0).tolist()
                pdf=np.asarray([engine.score_point(x,pool.centers[oid],dict(theta=0.,phi=0.,kappa=0.),1.,dimensions) for x in w])
                for method,elig in (("ok_robot",np.flatnonzero(np.isclose(ok,ok.min(),rtol=0,atol=1e-8))),
                                    ("bim_view",np.flatnonzero(bim==bim.max())),("mapg",np.flatnonzero(pdf==pdf.max()))):
                    scores[method]=pick(pf,start,w,elig)
                original,cut,allowed=baseline(pf,start,w,vis)
                scores["visibility"]=scores["conditional"]=original
                if original is not None:
                    orig_support=stance.stability(oid,w[original],cut)
                    if should_rerank(orig_support):
                        scores["conditional"],_=stance.choose(start,w,oid,cut,allowed,original)
            assert len(w)==old["pool"]==old_mapg["pool"]==cross["raw_size"]["wide"]
            def xyz(points,j):return None if j is None else points[j].tolist()
            for name,source in (("ok_robot","ok_robot"),("bim_view","bim_view"),("visibility","dual_view"),("mapg","mapg_near")):
                archived=(old_mapg if name=="mapg" else old)["methods"][source]
                assert xyz(w,scores[name])==archived["endpoint"],(dsname,key,name,"original endpoint drift")
            geo=raw_points(cross["pools"]["geometry"]); dual=raw_points(cross["pools"]["dual"])
            thin=raw_points(cross["pools"]["wide"])
            if len(w)>len(thin):
                priority=lambda j:sha(str((pool.seed,oid,island)).encode()+w[j].tobytes())
                subset=w[sorted(sorted(range(len(w)),key=priority)[:len(thin)])]
            else: subset=w
            assert np.array_equal(subset,thin), (key,"frozen subset drift")
            pools={"wide":w,"geometry":geo,"dual":dual}
            chosen={"wide/"+m:j for m,j in scores.items()}
            for p in ("geometry","dual"):
                for m,method in cross["pools"][p]["methods"].items(): chosen[p+"/"+m]=method["index"]
            runs={}; reused={}
            # Import previously physically executed dual trajectories only after endpoints are set.
            freeze=stored(REPAIR/"repair"/dsname/(key+".json.gz"))
            assert freeze["candidate_digest"]==sha(dual.tobytes()) and freeze["instance"]==oid and freeze["initial"]==initial
            for m in ("mapg","visibility"):
                group="dual/"+m
                pos=xyz(dual,chosen[group])
                track=freeze["methods"][m]
                assert track["goal"]==pos and np.linalg.norm(start-track["positions"][0])<.001
                validate_run(track,initial)
                runs[group]=track
                reused[group]="verified_dual_archive"
            for group in GROUPS:
                if group in runs:continue
                p,m=group.split("/")
                pos=xyz(pools[p],chosen[group])
                same=next((g for g,r in runs.items() if r["goal"]==pos),None)
                if same is not None:
                    runs[group]=runs[same];reused[group]="identical_endpoint:"+same
                    continue
                reset(env,ep,key)
                goal=np.array(pos,"f4") if pos is not None else None
                track=execute_new(env,goal,pool.centers.get(oid),h.forward_step_size,turn)
                validate_run(track,initial)
                runs[group]=track; reused[group]="executed"
            # All paths now finalized. Only now read annotations for the three-stage diagnosis.
            lab=stored(CROSS/"pools-exact/labels"/dsname/(key+".json.gz"))
            refs=np.ascontiguousarray([v.agent_state.position for g in ep.goals for v in g.view_points],dtype="f4")
            assert sha(refs.tobytes())==lab["reference_hash"]
            wide_mask=mask_full(pf,w,refs,cache)
            thin_mask=[j for j,v in enumerate(thin) if v.tobytes() in {w[k].tobytes() for k in wide_mask}]
            assert thin_mask==lab["pools"]["wide"]["indices"]
            masks={"wide":wide_mask}
            for p in ("geometry","dual"):
                assert lab["pools"][p]["digest"]==sha(pools[p].tobytes())
                masks[p]=lab["pools"][p]["indices"]
            # Keep unique trajectories once, link duplicate policies to their first trace.
            tracks={}; trace_id={}
            for g in GROUPS:
                pt=runs[g]["goal"]
                ident="none" if pt is None else sha(np.asarray(pt,"f4").tobytes())
                if ident in tracks: assert runs[g]==tracks[ident]
                else:tracks[ident]=runs[g]
                trace_id[g]=ident
            packed=dict(key=key,instance=oid,category=ep.object_category,initial=initial,origin=start.tolist(),
                      pools={p:dict(points=v.tolist(),digest=sha(v.tobytes()),eligible=masks[p]) for p,v in pools.items()},
                      thin_digest=sha(thin.tobytes()),orig_support=orig_support,selected=chosen,traces=tracks,trace_id=trace_id,
                      provenance=reused)
            store_record(record(dsname,key),packed)
            print(key,len(w),len(geo),sum(r["success"] for r in runs.values()),flush=True)
if __name__=="__main__":run(*sys.argv[1:])


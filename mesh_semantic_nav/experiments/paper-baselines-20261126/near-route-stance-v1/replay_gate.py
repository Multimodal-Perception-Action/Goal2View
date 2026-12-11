import math
import sys
import numpy as np
from paths_run import *
from runtime import reset
from run_scene import inputs, habitat, habitat_sim
from common import sha


def candidate_input(raw):
    entry=raw["pools"]["dual"]
    pts=np.ascontiguousarray(entry["points"],dtype="f4").reshape(-1,3)
    assert sha(pts.tobytes())==entry["digest"]
    return entry,pts


def visibility(rays,cam,pts,oid):
    eyes=pts.copy()
    eyes[:,1]+=cam[0]
    return rays.measure(eyes,oid,hfov=cam[1],vfov=cam[2])[0]


def baseline(pf,start,pts,vis):
    cutoff=max(4/48,.65*float(vis.max()))
    allowed=np.flatnonzero(vis>=cutoff)
    if not len(allowed):return None,cutoff,allowed
    p=habitat_sim.MultiGoalShortestPath()
    p.requested_start=np.asarray(start,"f4")
    p.requested_ends=pts[allowed]
    return (int(allowed[p.closest_end_point_index]) if pf.find_path(p) else None),cutoff,allowed


def distances(pf,start,pts):
    p=habitat_sim.ShortestPath()
    p.requested_start=np.asarray(start,"f4")
    out=[]
    for xyz in pts:
        p.requested_end=xyz
        out.append(float(p.geodesic_distance) if pf.find_path(p) else math.inf)
    return np.array(out)


def run(scene):
    ids=jobs("mp3d","diagnose")[scene]
    ds,cfg,_,cam,(rays,v,f)=inputs("mp3d",scene,ids)
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            key=scene+"/"+ep.episode_id
            raw=read_record("mp3d",key)
            entry,pts=candidate_input(raw)
            reset(env,ep,key)
            start=env.sim.get_agent_state().position
            pf=env.sim.pathfinder
            vis=visibility(rays,cam,pts,raw["instance"])
            idx,cut,allowed=baseline(pf,start,pts,vis)
            a,b=(entry["methods"][m]["index"] for m in ("visibility","mapg"))
            assert idx==a and a!=b
            lab=stored(BASE/"pools-exact"/"labels"/"mp3d"/(key+".json.gz"))["pools"]["dual"]
            assert lab["digest"]==entry["digest"] and a not in lab["indices"] and b in lab["indices"]
            dist=distances(pf,start,pts)
            assert np.isfinite(dist[[a,b]]).all()
            gap=float(dist[b]-dist[a])
            if b not in allowed:reason="visibility_gate"
            elif abs(gap)<=1e-4:reason="distance_tie"
            elif gap>0:reason="shortest_route"
            else:reason="native_multigoal_order"
            row=dict(key=key,category=ep.object_category,instance=raw["instance"],candidate_count=len(pts),
                     allowed_count=len(allowed),ours_idx=a,mapg_idx=b,ours_visible=float(vis[a]),mapg_visible=float(vis[b]),
                     threshold=cut,ours_route_m=float(dist[a]),mapg_route_m=float(dist[b]),extra_m=gap,
                     native_shortest_reproduced=True,reason=reason,within_one_step=gap<=cfg.habitat.simulator.forward_step_size+1e-6,
                     goal_separation_m=float(np.linalg.norm(pts[a]-pts[b])),digest=entry["digest"])
            save(ROOT/"diagnosis"/(key+".json"),row)

if __name__=="__main__":run(sys.argv[1])


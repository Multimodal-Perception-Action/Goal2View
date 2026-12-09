"""Replay original policies; all inputs to the observer are kept out of planning.
The optional endpoint intervention restricts only the first call to plan().
"""
import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from audit import ROOT, OUT, paths, load_table
sys.path[:0] = [str(ROOT/"official-run"), str(ROOT/"external-four-v1"),str(ROOT)]
import habitat
from paired_eval import read_episodes
from scene_scope import scoped_assets
from dual_map.hssd_policy import DualMapPolicy
from hov_policy import VoronoiPolicy

ACTORS={"dual":DualMapPolicy, "hov":VoronoiPolicy}


def finite(x):
    return float(x) if np.isfinite(x) else None


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def observe_run(env,cfg,ep,method,ref,anchor=None):
    env.current_episode=ep
    env.seed(ref["seed"])
    env.reset()
    actor=ACTORS[method](env.sim,ep.scene_id,ep.object_category,maps=ROOT/"dual_map/full_semantic_maps_v1",
        step_m=cfg.habitat.simulator.forward_step_size,turn_deg=cfg.habitat.simulator.turn_angle)
    poses=[np.array(env.sim.get_agent_state().position)]
    actions=[]
    plans=[]
    distances=[finite(env.get_metrics()["distance_to_goal"])]
    viewpoints=[view.agent_state.position for goal in ep.goals for view in goal.view_points]
    assert abs(distances[0]-env.sim.geodesic_distance(poses[0],viewpoints))<1e-5
    native_plan=actor.plan

    def observe_plan(pos):
        t=len(actions)
        # Endpoint-only interventions use the original controller and STOP predicate.
        original_targets=actor.target
        anchor_active = anchor is not None and not plans
        if anchor_active:
            assert original_targets[tuple(anchor)]
            restricted=np.zeros_like(original_targets)
            restricted[tuple(anchor)]=True
            actor.target=restricted
        try:
            ok=native_plan(pos)
        finally:
            actor.target=original_targets
        event={"step":t,"ok":bool(ok)}
        if not plans:
            event.update(target_hash=digest(original_targets),free_hash=digest(actor.free),target_cells=int(original_targets.sum()))
        if ok:
            route=np.asarray(actor.route)
            end=route[-1]
            rc=actor.rc(end)
            snap=np.asarray(actor.pf.snap_point(np.array([end[0],pos[1],end[1]],np.float32)))
            gd=None
            if np.isfinite(snap).all() and np.linalg.norm(snap[[0,2]]-end)<.05 and abs(snap[1]-pos[1])<.3:
                gd=finite(env.sim.geodesic_distance(snap,viewpoints))
            event.update(endpoint=list(map(int,rc)),owner=int(actor.owner[rc]),end_geodesic=gd,route_hash=digest(route),
                cells=len(route),plan_length=float(np.linalg.norm(np.diff(route,axis=0),axis=1).sum()))
        plans.append(event)
        return ok
    actor.plan=observe_plan
    while not env.episode_over:
        a=actor.act().lower()
        env.step(a)
        actions.append(a)
        poses.append(np.array(env.sim.get_agent_state().position))
        distances.append(finite(env.get_metrics()["distance_to_goal"]))
    metrics=env.get_metrics()
    final=distances[-1]
    path=np.asarray(poses)
    score=float(metrics["success"])
    assert (score==1) == (actions[-1]=="stop" and final is not None and final<.1)
    comparisons={}
    if anchor is None:
        same=(actions==ref["actions"])
        err=float(np.linalg.norm(path-np.asarray(ref["positions"]),axis=1).max()) if len(path)==len(ref["positions"]) else None
        comparisons=dict(actions_equal=same,max_pose_error=err,score_equal=(score==ref["success"]),
            final_error=abs(final-ref["final_geodesic"]) if final is not None and ref["final_geodesic"] is not None else None)
    else:
        comparisons["matches_archived_actions"]=actions==ref["actions"]
    return dict(success=int(score),stop=actor.stop_reason,steps=len(actions),plans=plans,final=final,
        min_geodesic=min(v for v in distances if v is not None),ever_inside=any(v is not None and v<.1 for v in distances),
        length=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),**comparisons)


def run_scene(scene,keys,args):
    pilots=json.loads((ROOT/"frozen/freeze.json").read_bytes())["smoke_scenes"]
    assets=ROOT/"pilot-data/scene_datasets/hssd-hab" if scene in pilots else scoped_assets(scene)
    ds,sc=read_episodes(ROOT,Path(os.environ["RELEASE"]),SimpleNamespace(scene=scene,split="full",only=None,assets=assets))
    cfg=habitat.get_config("benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml",overrides=[
        "habitat.simulator.navmesh_include_static_objects=true","habitat.environment.iterator_options.shuffle=false",
        "habitat.simulator.scene_dataset="+str(sc),"habitat.simulator.habitat_sim_v0.gpu_device_id=1"])
    assert cfg.habitat.task.measurements.success.success_distance==.1 and cfg.habitat.environment.max_episode_steps==500
    dest=OUT/"cases"/scene
    dest.mkdir(parents=True,exist_ok=True)
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            key=scene+"/"+ep.episode_id
            output=dest/(ep.episode_id+".json")
            if key not in keys or output.exists(): continue
            ref={m:json.loads(f.read_bytes()) for m,f in paths(key).items()}
            obs={m:observe_run(env,cfg,ep,m,ref[m]) for m in ACTORS}
            verified=all(o["actions_equal"] and o["score_equal"] and o["max_pose_error"] is not None and o["max_pose_error"]<1e-4 for o in obs.values())
            result=dict(key=key,category=ep.object_category,verified=verified,original=obs,controlled={})
            starts={m: (o["plans"][0] if o["plans"] else {}) for m,o in obs.items()}
            if all(p.get("ok") for p in starts.values()) and starts["dual"]["endpoint"]!=starts["hov"]["endpoint"] and verified:
                for m in ACTORS:
                    for target_method in ACTORS:
                        result["controlled"][m+"_to_"+target_method]=observe_run(env,cfg,ep,m,ref[m],starts[target_method]["endpoint"])
            tmp=output.with_suffix(".tmp")
            tmp.write_text(json.dumps(result,allow_nan=False))
            tmp.replace(output)
            print(f"REPLAY {key} verified={verified} controls={len(result['controlled'])}",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("shard",type=int);p.add_argument("count",type=int)
    args=p.parse_args()
    scenes=defaultdict(set)
    for r in load_table():
        if float(r["dual_SR"])!=float(r["hovsg_SR"]):
            scenes[r["key"].split("/")[0]].add(r["key"])
    for scene in sorted(scenes)[args.shard::args.count]:
        if not all((OUT/"cases"/(k+".json")).exists() for k in scenes[scene]):
            run_scene(scene,scenes[scene],args)
if __name__=="__main__": main()

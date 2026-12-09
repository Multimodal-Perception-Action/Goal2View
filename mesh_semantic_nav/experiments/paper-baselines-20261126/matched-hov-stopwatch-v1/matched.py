"""Matched HSSD navigation. The scorer observes native metrics after each action."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

D = Path(__file__).resolve().parent
E = D.parent
V = E / "visibility-endpoint-v1"
sys.path[:0] = [str(V), str(V/"ray-deps"), str(E/"external-four-v1"), str(E/"official-run"), str(E)]
from evaluate import load_input, finite
from hov_policy import VoronoiPolicy
from mesh_views import SceneRays
from policy import VisibilityPolicy
from dual_map.hssd_policy import DualMapPolicy
import habitat
import habitat_sim


class VisibleSkeleton(VisibilityPolicy, VoronoiPolicy):
    """VisibilityPolicy.plan selects the mask, then calls VoronoiPolicy.plan via super()."""


def ids(phase):
    if phase == "pilot":
        return set((E/"frozen/smoke-ids.txt").read_text().splitlines())
    with (E/"external-four-v1/results/paired-1248.csv").open(encoding="utf-8-sig") as fp:
        return {r["key"] for r in csv.DictReader(fp)}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(scene, phase):
    keys = ids(phase)
    ds, sc, maps, src = load_input("val",scene,set())
    cfg = habitat.get_config("benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml",overrides=[
        "habitat.simulator.navmesh_include_static_objects=true",
        "habitat.environment.iterator_options.shuffle=false",
        "habitat.simulator.scene_dataset="+str(sc),
        "habitat.simulator.habitat_sim_v0.gpu_device_id="+os.environ["VIS_GPU"]])
    assert habitat_sim.__version__=="0.2.5" and cfg.habitat.task.measurements.success.success_distance==.1
    assert cfg.habitat.environment.max_episode_steps==500 and cfg.habitat.task.measurements.distance_to_goal.distance_to=="VIEW_POINTS"
    simcfg = cfg.habitat.simulator
    sensor=simcfg.agents.main_agent.sim_sensors.rgb_sensor
    hfov=np.deg2rad(sensor.hfov)
    camera=(sensor.position[1],hfov,2*np.arctan(np.tan(hfov/2)*sensor.height/sensor.width))
    rays=SceneRays(src/"assembled/scenes"/(scene+".glb"),src/"habitat/scenes"/(scene+".scene_instance.json"),maps/(scene+".json"))
    features={}
    target_dir=D/"runs"/scene
    target_dir.mkdir(parents=True, exist_ok=True)
    with habitat.Env(config=cfg, dataset=ds) as env:
        for ep in ds.episodes:
            key=scene+"/"+ep.episode_id
            dest=target_dir/(ep.episode_id+".json.gz")
            if key not in keys or dest.exists():
                continue
            pilot=key in ids("pilot")
            seed=int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%(2**31-1)
            rows={}
            for route in (["grid","skeleton"] if pilot else ["skeleton"]):
                for mode in (["original","select","stop","both"] if pilot else ["select","stop","both"]):
                    env.current_episode=ep
                    env.seed(seed)
                    env.reset()
                    pos=np.asarray(env.sim.get_agent_state().position)
                    assert np.linalg.norm(pos-ep.start_position)<.01
                    dist=finite(env.get_metrics()["distance_to_goal"])
                    initial=dist
                    reached=(dist is not None and dist<.1)
                    first=0 if reached else None
                    args=(env.sim,scene,ep.object_category)
                    kw=dict(maps=maps, step_m=simcfg.forward_step_size, turn_deg=simcfg.turn_angle)
                    if mode=="original":
                        actor=(DualMapPolicy if route=="grid" else VoronoiPolicy)(*args,**kw)
                    else:
                        impl=VisibilityPolicy if route=="grid" else VisibleSkeleton
                        actor=impl(*args,**kw,rays=rays,camera=camera,features=features,
                                   select=mode in ("select","both"),stop=mode in ("stop","both"))
                    positions=[pos.tolist()]
                    actions=[]
                    length=0.
                    t=time.monotonic()
                    while not env.episode_over:
                        action=actor.act().lower()
                        env.step(action)
                        actions.append(action)
                        nxt=np.asarray(env.sim.get_agent_state().position)
                        length+=float(np.linalg.norm(nxt-pos))
                        pos=nxt
                        positions.append(pos.tolist())
                        metrics=env.get_metrics()
                        dist=finite(metrics["distance_to_goal"])
                        if first is None and dist is not None and dist<.1:
                            first=len(actions)
                    success=int(metrics["success"])
                    spl=finite(metrics["spl"])
                    assert success==int(actions[-1]=="stop" and dist is not None and dist<.1)
                    assert (spl is None and initial is None) or abs(spl-success*initial/max(initial,length,1e-9))<1e-4
                    record=dict(key=key,seed=seed,success=success,spl=spl,initial=initial,final=dist,
                                first_entry=first,length_m=length,steps=len(actions),actions=actions,positions=positions,
                                seconds=time.monotonic()-t,trace=actor.trace,stop=actor.stop_reason)
                    if pilot and (route=="grid" or mode=="original"):
                        if route=="grid":
                            ref=json.loads((V/"runs/val"/(key+".json")).read_bytes())[mode]
                        else:
                            ref=json.loads((E/"external-four-v1/runs/hovsg/full"/(key+".json")).read_bytes())
                        assert ref["actions"]==actions and np.array_equal(ref["positions"],positions) and ref["success"]==success,(key,route,mode)
                        record["archive_match"]=True
                    rows[route+"_"+mode]=record
            tmp=dest.with_suffix(".partial")
            with gzip.open(tmp,"wt") as fp:
                json.dump(rows,fp,allow_nan=False,separators=(",",":"))
            tmp.replace(dest)
            print("DONE",key,{k:r["success"] for k,r in rows.items()},flush=True)


if __name__=="__main__":
    run(sys.argv[2],sys.argv[1])


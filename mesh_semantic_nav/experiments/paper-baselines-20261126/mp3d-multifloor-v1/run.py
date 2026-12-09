"""Native Habitat evaluation. Only this harness has access to episode annotations."""
import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
OLD=OUT.parent/"mp3d-objectnav-transfer-v1"
sys.path.insert(0,str(OLD))
import episode_eval as historical
import habitat
from habitat.datasets.object_nav.object_nav_dataset import ObjectNavDatasetV1
from habitat.config import read_write
from policy import VisibilityPolicy
from diagnosis import inspect_first_action
import dual_map.hssd_policy as original
from fast_eval import multi
original.multi_source_goals=multi

def write(path,doc):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(doc,allow_nan=False))
    temp.replace(path)

def run(scene,phase):
    manifest=json.loads((OUT/"manifest.json").read_bytes())
    episodes=manifest["tasks"][scene]
    folder=OUT/("diagnostics" if phase=="diagnose" else "runs")/scene
    folder.mkdir(exist_ok=True,parents=True)
    ids=[i for i,g in episodes.items() if (phase=="full" or g!="remaining") and not (folder/(i+".json")).exists()]
    if not ids:return
    ds=ObjectNavDatasetV1()
    with gzip.open(OLD/"data/val/content"/(scene+".json.gz"),"rt") as file:ds.from_json(file.read())
    for ep in ds.episodes:ep.scene_id=historical.F["meshes"][scene]
    es={e.episode_id:e for e in ds.episodes}
    ds.episodes=[es[i] for i in ids]
    cfg=habitat.get_config("benchmark/nav/objectnav/objectnav_mp3d.yaml",overrides=["habitat.environment.iterator_options.shuffle=false","habitat.simulator.habitat_sim_v0.gpu_device_id=1"])
    assert cfg.habitat.task.measurements.distance_to_goal.distance_to=="VIEW_POINTS"
    assert cfg.habitat.task.measurements.success.success_distance==.1 and cfg.habitat.environment.max_episode_steps==500
    rgb=cfg.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor
    hfov=np.deg2rad(rgb.hfov)
    camera=(rgb.position[1],hfov,2*np.arctan(np.tan(hfov/2)*rgb.height/rgb.width))
    with read_write(cfg):cfg.habitat.simulator.agents.main_agent.sim_sensors={}
    geom=historical.rays(scene)
    maps=OLD/"maps/known"
    opts=dict(maps=maps,rays=geom,camera=camera,features={},select=True,stop=True,
              step_m=cfg.habitat.simulator.forward_step_size,turn_deg=cfg.habitat.simulator.turn_angle)
    with habitat.Env(config=cfg,dataset=ds) as env:
        surface=None
        for i in ids:
            ep=es[i];key=scene+"/"+i
            env.current_episode=ep;env.seed(int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%(2**31-1));env.reset()
            p=np.asarray(env.sim.get_agent_state().position)
            assert np.linalg.norm(p-ep.start_position)<.01
            initial=float(env.get_metrics()["distance_to_goal"])
            old=json.loads((OLD/"runs/dual"/scene/(i+".json")).read_bytes())
            assert old["goal"]==ep.object_category and abs(initial-old["initial"])<1e-4
            if phase=="diagnose":
                policy=VisibilityPolicy(env.sim,scene,ep.object_category,**opts)
                diag=inspect_first_action(policy)
                write(folder/(i+".json"),dict(key=key,group=episodes[i],**diag))
                continue
            if surface is None:
                from surface import Surface
                from nav3d import Navigator
                surface=Surface(env.sim.pathfinder,maps,scene,geom,camera,opts["step_m"],np.deg2rad(opts["turn_deg"]),OUT/"cache")
            actor=Navigator(env.sim,surface,ep.object_category)
            actions=[];positions=[p.tolist()];length=0.
            while not env.episode_over:
                act=actor.act().lower();env.step(act);actions.append(act)
                q=np.asarray(env.sim.get_agent_state().position)
                length+=float(np.linalg.norm(p-q));positions.append(q.tolist());p=q
            metrics=env.get_metrics();success=int(metrics["success"]);spl=float(metrics["spl"])
            final=float(metrics["distance_to_goal"])
            assert success==int(actions[-1]=="stop" and final<.1)
            if initial>0:assert abs(spl-success*initial/max(initial,length))<1e-4
            write(folder/(i+".json"),dict(key=key,group=episodes[i],category=ep.object_category,success=success,spl=spl,
                  initial=initial,final=final if np.isfinite(final) else None,stop=actor.stop_reason,steps=len(actions),
                  actions=actions,positions=positions,length_m=length,plans=actor.trace,old_success=old["success"],old_spl=old["spl"]))
if __name__=="__main__":run(*sys.argv[1:])

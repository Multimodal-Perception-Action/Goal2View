"""Run originally released HM3D validation tasks from a locally available scene."""
import csv
import gzip
import hashlib
import json
import math
import os
import sys
import zipfile
from pathlib import Path
from statistics import mean

import numpy as np

OUT = Path(__file__).resolve().parent
E = OUT.parent
sys.path[:0] = [str(E/"mp3d-multifloor-v1"),str(E/"visibility-endpoint-v1")]
import habitat
from habitat.config import read_write
from habitat.datasets.object_nav.object_nav_dataset import ObjectNavDatasetV1
from known_mesh import build
from surface import Surface
from nav3d import Navigator


def run():
    old = "--slice" in sys.argv[1:]
    dest = OUT/"slice" if old else OUT
    dest.mkdir(exist_ok=True)
    scene = "GLAQ4DNUx5U"
    root = Path(os.environ["RELEASE"])/"hm3d-background/example"
    source = root/("00861-"+scene)
    config = root/"hm3d_annotated_example_basis.scene_dataset_config.json"
    with zipfile.ZipFile(OUT/"objectnav.zip") as z:
        files = [n for n in z.namelist() if "/val/content/" in n and n.endswith(".json.gz")]
        assert len(files) == 36
        name, = [n for n in files if n.endswith("/"+scene+".json.gz")]
        data = gzip.decompress(z.read(name))
    doc = json.loads(data)
    ds = ObjectNavDatasetV1()
    ds.from_json(data.decode())
    for ep in ds.episodes:
        assert ep.scene_id.endswith(scene+".basis.glb")
        ep.scene_id = str(source/(scene+".basis.glb"))
        ep.scene_dataset_config = str(config)
    assert len(ds.episodes) == len({e.episode_id for e in ds.episodes}) == 30
    ids = sorted(ds.episodes,key=lambda e:int(e.episode_id))
    pilot = {next(e.episode_id for e in ids if e.object_category==category)
             for category in sorted({e.object_category for e in ids})}
    plan = dict(scene=scene,split="val",episode_sha256=hashlib.sha256(data).hexdigest(),
                tasks=[e.episode_id for e in ids],pilot=sorted(pilot),full_val_scenes=len(files))
    (dest/"manifest.json").write_text(json.dumps(plan,indent=2))
    cfg = habitat.get_config("benchmark/nav/objectnav/objectnav_hm3d.yaml",overrides=[
        "habitat.simulator.scene_dataset="+str(config),"habitat.environment.iterator_options.shuffle=false"])
    h = cfg.habitat
    assert h.task.measurements.success.success_distance==.1 and h.task.measurements.distance_to_goal.distance_to=="VIEW_POINTS"
    assert h.environment.max_episode_steps==500
    rgb = h.simulator.agents.main_agent.sim_sensors.rgb_sensor
    hfov = np.deg2rad(rgb.hfov)
    camera = rgb.position[1],hfov,2*np.arctan(np.tan(hfov/2)*rgb.height/rgb.width)
    with read_write(cfg):
        h.simulator.agents.main_agent.sim_sensors = {}
    maps,rays,bounds = build(source,scene,OUT,set(doc["category_to_task_category_id"]))
    (dest/"runs").mkdir(exist_ok=True)
    if old:
        from policy import VisibilityPolicy
        from dual_map import hssd_policy
        sys.path.append(str(E/"mp3d-objectnav-transfer-v1"))
        from fast_eval import multi
        hssd_policy.multi_source_goals = multi
    features = {}
    with habitat.Env(config=cfg,dataset=ds) as env:
        surface = None
        for e in sorted(ids,key=lambda e:e.episode_id not in pilot):
            path = dest/"runs"/(e.episode_id+".json")
            if path.exists():
                continue
            env.current_episode=e
            key=scene+"/"+e.episode_id
            env.seed(int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%(2**31-1))
            env.reset()
            p = np.asarray(env.sim.get_agent_state().position)
            assert np.linalg.norm(p-e.start_position)<.01
            initial = float(env.get_metrics()["distance_to_goal"])
            assert math.isfinite(initial) and initial>0
            if surface is None:
                pf = env.sim.pathfinder
                nav = np.asarray(pf.get_bounds())
                print("world bounds",bounds.tolist(),"nav bounds",nav.tolist(),flush=True)
                assert np.all(nav[0]>=bounds[0]-1) and np.all(nav[1]<=bounds[1]+1)
                surface=Surface(pf,maps,scene,rays,camera,h.simulator.forward_step_size,
                                np.deg2rad(h.simulator.turn_angle),OUT/"cache")
            if old:
                actor=VisibilityPolicy(env.sim,scene,e.object_category,maps=maps,rays=rays,camera=camera,
                                       step_m=h.simulator.forward_step_size,turn_deg=h.simulator.turn_angle,
                                       select=True,stop=True,features=features)
            else:
                actor=Navigator(env.sim,surface,e.object_category)
            actions,positions=[],[p.tolist()]
            while not env.episode_over:
                a=actor.act().lower()
                env.step(a)
                actions.append(a)
                positions.append(env.sim.get_agent_state().position.tolist())
            m=env.get_metrics()
            success,spl,final=int(m["success"]),float(m["spl"]),float(m["distance_to_goal"])
            length=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
            assert success==int(actions[-1]=="stop" and final<.1)
            assert abs(spl-success*initial/max(initial,length))<1e-4
            row=dict(key=key,category=e.object_category,success=success,spl=spl,initial=initial,
                     final=final if math.isfinite(final) else None, length_m=length, stop=actor.stop_reason,
                     actions=actions,positions=positions,plans=actor.trace)
            temp=path.with_suffix(".tmp")
            temp.write_text(json.dumps(row,allow_nan=False))
            temp.replace(path)
            print(key,success,spl,flush=True)
    rows=[json.loads((dest/"runs"/(e.episode_id+".json")).read_bytes()) for e in ids]
    with (dest/"episodes.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["key","category","success","spl","initial","final","length_m","stop"],extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    summary=dict(scene=scene,tasks=len(rows),hits=sum(r["success"] for r in rows),
                 sr=mean(r["success"] for r in rows),spl=mean(r["spl"] for r in rows))
    (dest/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


if __name__=="__main__":
    run()

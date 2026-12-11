"""Read-only pre-action diagnosis with the same native ObjectNav sensors and measures."""
import argparse
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import habitat
import numpy as np
from paired_eval import read_episodes
from scene_scope import scoped_assets


def main():
    p=argparse.ArgumentParser()
    p.add_argument("scene")
    p.add_argument("--exclude-furniture-diagnostic", action="store_true")
    p.add_argument("--gpu", type=int, default=1)
    a=p.parse_args()
    root=Path(os.environ["E"])
    args=SimpleNamespace(scene=a.scene, assets=scoped_assets(a.scene), split="full",only=None)
    ds, scene_config=read_episodes(root,Path(os.environ["RELEASE"]),args)
    static=not a.exclude_furniture_diagnostic
    cfg=habitat.get_config("benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml",
        overrides=["habitat.simulator.navmesh_include_static_objects="+str(static).lower(),
                   "habitat.environment.iterator_options.shuffle=false",
                   "habitat.simulator.scene_dataset="+str(scene_config),
                   "habitat.simulator.habitat_sim_v0.gpu_device_id="+str(a.gpu)])
    rows=[]
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            env.current_episode=ep
            env.reset()
            d=float(env.get_metrics()["distance_to_goal"])
            pf=env.sim.pathfinder
            pos=np.asarray(ep.start_position)
            points=[v.agent_state.position for g in ep.goals for v in g.view_points]
            start_snap=pf.snap_point(pos)
            start_valid=bool(np.isfinite(start_snap).all())
            start_island=pf.get_island(start_snap) if start_valid else None
            goals_on_island=0
            if start_valid:
                for pt in points:
                    snapped=pf.snap_point(pt)
                    if np.isfinite(snapped).all() and pf.get_island(snapped)==start_island:
                        goals_on_island+=1
            rows.append(dict(id=ep.episode_id,category=ep.object_category,
                             archive=ep.info["geodesic_distance"],
                             runtime=d if math.isfinite(d) else None,
                             start_snap_m=float(np.linalg.norm(start_snap-pos)) if start_valid else None,
                             num_viewpoints=len(points),same_island=goals_on_island))
    folder=root/"official-run/input-audit"/a.scene
    folder.mkdir(parents=True,exist_ok=True)
    name="benchmark-static" if static else "without-static-diagnostic"
    (folder/(name+".json")).write_text(json.dumps(rows,indent=2,allow_nan=False))
    print("SCOPED_AUDIT",a.scene,name,len(rows),"invalid",sum(r["runtime"] is None for r in rows),flush=True)


if __name__=="__main__":
    main()

"""Identify score-side historical goal views by their independently archived Euclidean distance."""
import argparse
import gzip
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import habitat
import habitat_sim
from habitat.datasets.object_nav.object_nav_dataset import ObjectNavDatasetV1
from full_materialize import RELEASE

def main():
    p=argparse.ArgumentParser();p.add_argument("scene");p.add_argument("assets",type=Path);p.add_argument("out",type=Path);p.add_argument("--gpu",type=int,default=1)
    a=p.parse_args()
    with ZipFile(RELEASE/"hssd/objectnav/objectnav_hssd-hab_v0.2.5.zip") as z:
        raw=gzip.decompress(z.read("val/content/"+a.scene+".json.gz")).decode()
    public=json.loads(raw);ds=ObjectNavDatasetV1();ds.from_json(raw)
    cfgpath=a.assets/"hssd-hab.scene_dataset_config.json"
    for ep in ds.episodes:ep.scene_dataset_config=str(cfgpath)
    cfg=habitat.get_config("benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml",overrides=[
        "habitat.simulator.navmesh_include_static_objects=true","habitat.environment.iterator_options.shuffle=false",
        "habitat.simulator.scene_dataset="+str(cfgpath),"habitat.simulator.habitat_sim_v0.gpu_device_id="+str(a.gpu)])
    answers={}
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep,raw_ep in zip(ds.episodes,public["episodes"]):
            env.current_episode=ep;env.reset();pf=env.sim.pathfinder;ref=raw_ep["info"]
            goals=public["goals_by_category"][a.scene+"_"+raw_ep["object_category"]]
            targets=[g for g in goals if int(g["object_id"])==int(ref["closest_goal_object_id"])]
            start=np.asarray(ep.start_position);selected=[]
            for goal in targets:
                for j,view in enumerate(goal["view_points"]):
                    point=np.asarray(view["agent_state"]["position"])
                    e=float(np.linalg.norm(start-point))
                    # Positions and both distances are rounded to 5 decimal places in the original ZIP.
                    # Three independent axes of rounded endpoints add < 2.3e-5 m to a distance.
                    if abs(e-ref["euclidean_distance"])>2.3e-5:continue
                    q=habitat_sim.ShortestPath();q.requested_start=start;q.requested_end=point
                    ok=pf.find_path(q)
                    selected.append(dict(view_index=j,euclidean=e,geodesic=float(q.geodesic_distance) if ok else None))
            native=float(env.get_metrics()["distance_to_goal"])
            answers[ep.episode_id]=dict(archive=ref["geodesic_distance"],archived_euclidean=ref["euclidean_distance"],
                all_viewpoint_metric=native if np.isfinite(native) else None,candidates=selected)
    with a.out.open("x") as f:json.dump(answers,f,indent=2,allow_nan=False)
    unique=[r for r in answers.values() if len(r["candidates"])==1 and r["candidates"][0]["geodesic"] is not None]
    errs=[abs(r["candidates"][0]["geodesic"]-r["archive"]) for r in unique]
    print(a.scene,"unique",len(unique),"within 1mm",sum(x<.001 for x in errs),"median",np.median(errs) if errs else None,
        "max",max(errs,default=None),"episode1",answers["1"],flush=True)

if __name__=="__main__":main()

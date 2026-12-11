"""Scorer-side sensitivity only. Recompute each navmesh on the same scene and compare original start distances."""
import argparse
import gzip
import json
from pathlib import Path
from zipfile import ZipFile
import habitat
import habitat_sim as hs
import numpy as np
from habitat.datasets.object_nav.object_nav_dataset import ObjectNavDatasetV1
from full_materialize import E, RELEASE

def main():
    p=argparse.ArgumentParser();p.add_argument("scene");p.add_argument("assets",type=Path);p.add_argument("--gpu",type=int,default=1);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    with ZipFile(RELEASE/"hssd/objectnav/objectnav_hssd-hab_v0.2.5.zip") as z:
        raw=gzip.decompress(z.read("val/content/"+a.scene+".json.gz")).decode()
    scene=json.loads(raw);ds=ObjectNavDatasetV1();ds.from_json(raw)
    config=a.assets/"hssd-hab.scene_dataset_config.json"
    for ep in ds.episodes:ep.scene_dataset_config=str(config)
    settings=habitat.get_config("benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml",overrides=[
        "habitat.simulator.navmesh_include_static_objects=true","habitat.environment.iterator_options.shuffle=false",
        "habitat.simulator.scene_dataset="+str(config),"habitat.simulator.habitat_sim_v0.gpu_device_id="+str(a.gpu)])
    variants=[("benchmark",{}),("default_radius",dict(agent_radius=.1)),
        ("default_height",dict(agent_height=1.5)),("both_simulator_defaults",dict(agent_radius=.1,agent_height=1.5)),
        ("half_vertical_voxel",dict(cell_height=.1)),("half_horizontal_voxel",dict(cell_size=.025)),
        ("higher_step",dict(agent_max_climb=.30)),("lower_step",dict(agent_max_climb=.10))]
    outputs={}
    with habitat.Env(config=settings,dataset=ds) as env:
        env.reset();sim=env.sim
        for label,params in variants:
            nav=hs.NavMeshSettings();nav.set_defaults();nav.agent_height=.88;nav.agent_radius=.18;nav.include_static_objects=True
            for k,v in params.items():setattr(nav,k,v)
            pf=hs.PathFinder();assert sim.recompute_navmesh(pf,nav)
            rows={}
            for ep in scene["episodes"]:
                views=np.asarray([v["agent_state"]["position"] for obj in scene["goals_by_category"][a.scene+"_"+ep["object_category"]] for v in obj["view_points"]],np.float32)
                start=np.asarray(ep["start_position"],np.float32);q=hs.MultiGoalShortestPath()
                q.requested_start=start;q.requested_ends=views
                ok=pf.find_path(q);d=float(q.geodesic_distance) if ok else None
                rows[ep["episode_id"]]={"geodesic":d,"archive":ep["info"]["geodesic_distance"],"abs_error":abs(d-ep["info"]["geodesic_distance"]) if ok else None,"start_island":int(pf.get_island(start))}
            diffs=[r["abs_error"] for r in rows.values() if r["geodesic"] is not None]
            summary={"finite":len(diffs),"within_1cm":sum(d<=.01 for d in diffs),"median_error":float(np.median(diffs)),"max_error":max(diffs),"area":float(pf.navigable_area),"islands":int(pf.num_islands),"episode1":rows["1"]}
            outputs[label]=dict(params=params,summary=summary,rows=rows)
            print(label,summary,flush=True)
    with a.out.open("x") as f:json.dump(outputs,f,indent=2)
if __name__=="__main__":main()

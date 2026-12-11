"""Scorer-side only: exact isolation of start, released view points, islands and stage geometry."""
import argparse
from collections import Counter
import gzip
import json
import shutil
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np

from full_materialize import BASE, E, RELEASE, DST, rows_for_scene

def isolated_view(scene,root):
    manifest=json.loads((BASE/"assets-manifest.json").read_bytes())
    ready=json.loads((BASE/"ready"/(scene+".json")).read_bytes())
    paths=[r["path"] for r in rows_for_scene(manifest,scene)]+list(ready["other_files"])
    for rel in paths:
        target=root/rel
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(DST/rel,target)
    return root

def finite(x):
    if isinstance(x,np.ndarray):return [finite(v) for v in x]
    return float(x) if np.isfinite(x) else None

def main():
    import habitat
    import habitat_sim
    from habitat.datasets.object_nav.object_nav_dataset import ObjectNavDatasetV1
    p=argparse.ArgumentParser();p.add_argument("scene");p.add_argument("label")
    p.add_argument("--assets",type=Path);p.add_argument("--gpu",type=int,default=1)
    args=p.parse_args()
    folder=E/"dual_map/topology-diagnostics"/args.scene
    folder.mkdir(parents=True,exist_ok=True)
    assets=args.assets or isolated_view(args.scene,folder/"current-scene-only")
    conf=assets/"hssd-hab.scene_dataset_config.json"
    with ZipFile(RELEASE/"hssd/objectnav/objectnav_hssd-hab_v0.2.5.zip") as z:
        raw=gzip.decompress(z.read("val/content/"+args.scene+".json.gz")).decode()
    doc=json.loads(raw);ds=ObjectNavDatasetV1();ds.from_json(raw)
    for ep in ds.episodes:ep.scene_dataset_config=str(conf)
    report=dict(scene=args.scene,assets=str(assets),sim=habitat_sim.__version__,variants={})
    for furniture in [True,False]:
        cfg=habitat.get_config("benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml",overrides=[
            "habitat.simulator.navmesh_include_static_objects="+str(furniture).lower(),
            "habitat.environment.iterator_options.shuffle=false","habitat.simulator.scene_dataset="+str(conf),
            "habitat.simulator.habitat_sim_v0.gpu_device_id="+str(args.gpu)])
        with habitat.Env(config=cfg,dataset=ds) as env:
            sim=env.sim;pf=sim.pathfinder
            result=dict(objects=sim.get_rigid_object_manager().get_num_objects(),bounds=[finite(np.asarray(a)) for a in pf.get_bounds()],
                area=float(pf.navigable_area),episodes={})
            for ep in ds.episodes:
                env.current_episode=ep;env.reset()
                start=np.array(ep.start_position,dtype=np.float32)
                viewpoints=np.asarray([p["agent_state"]["position"] for goal in doc["goals_by_category"][args.scene+"_"+ep.object_category]
                                        for p in goal["view_points"]],dtype=np.float32)
                start_snap=np.asarray(pf.snap_point(start))
                ref=float(env.get_metrics()["distance_to_goal"])
                detail=dict(start=start.tolist(),category=ep.object_category,archive=ep.info["geodesic_distance"],
                    scorer=finite(ref),start_navigable=bool(pf.is_navigable(start)),
                    start_snap=finite(start_snap),start_snap_dist=finite(np.linalg.norm(start-start_snap)),reference_views=len(viewpoints))
                if ep.episode_id=="1" or not np.isfinite(ref):
                    endpoints=[np.asarray(pf.snap_point(v)) for v in viewpoints]
                    dsnap=np.linalg.norm(viewpoints-endpoints,axis=1);valid=np.isfinite(dsnap)
                    nav=[bool(pf.is_navigable(v)) for v in viewpoints]
                    reachable=[]
                    for v in viewpoints:
                        qry=habitat_sim.ShortestPath();qry.requested_start=start;qry.requested_end=v
                        if pf.find_path(qry):reachable.append(float(qry.geodesic_distance))
                    detail.update(navigable_viewpoints=sum(nav),reachable_viewpoints=len(reachable),
                        finitesnap_viewpoints=int(sum(valid)),min_geodesic=finite(min(reachable,default=np.inf)),
                        viewpoint_snap_p50=finite(np.median(dsnap[valid])) if valid.any() else None)
                    if hasattr(pf,"get_island"):
                        detail["start_island"]=int(pf.get_island(start))
                        detail["viewpoint_islands"]=dict(Counter(int(pf.get_island(v)) for v in viewpoints))
                    if np.isfinite(start_snap).all():
                        q=habitat_sim.MultiGoalShortestPath();q.requested_start=start_snap;q.requested_ends=viewpoints
                        detail["snapped_start_geo"]=finite(q.geodesic_distance) if pf.find_path(q) else None
                result["episodes"][ep.episode_id]=detail
            report["variants"]["furniture" if furniture else "bare_stage"]=result
            print(args.label,furniture,result["area"],result["episodes"].get("1"),flush=True)
    dst=folder/(args.label+".json")
    if dst.exists():raise ValueError("would overwrite prior diagnosis")
    dst.write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":main()

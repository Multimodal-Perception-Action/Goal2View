"""Read original public HSSD episodes; release scorer viewpoints stay inside Habitat and the audit."""
import gzip
import json
import os
from pathlib import Path
import sys
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parent
E=ROOT.parent
sys.path.insert(0,str(E/"known-mesh-external-v1"))
from run_scene import habitat, ObjectNavDatasetV1, read_write, capture_geometry, SceneRays

def manifest(ds):
    if ds!="hssd-holdout":raise KeyError(ds)
    tasks=json.loads((ROOT/"holdout-frozen.json").read_bytes())["tasks"]
    return dict(full=tasks,pilot={s:ids[:1] for s,ids in tasks.items()})

def inputs(ds,scene,ids):
    selected=manifest(ds)["full"][scene]
    ids=list(map(str,ids))
    assert set(ids)<=set(selected)
    omitted=set(ids)
    tag=json.loads((ROOT/"assets"/scene/"ready.json").read_bytes())
    path=Path(tag["asset_root"])
    maps=ROOT/"maps"; src=path/"source"
    scene_cfg=path/"native/hssd-hab.scene_dataset_config.json"
    pack=Path(os.environ["RELEASE"])/"hssd/objectnav/objectnav_hssd-hab_v0.2.5.zip"
    with zipfile.ZipFile(pack) as z:
        doc=json.loads(gzip.decompress(z.read("train/content/"+scene+".json.gz")))
    rows=[r for r in doc["episodes"] if str(r["episode_id"]) in omitted]
    assert len(rows)==len(omitted)
    doc["episodes"]=rows
    dataset=ObjectNavDatasetV1();dataset.from_json(json.dumps(doc))
    for ep,row in zip(dataset.episodes,rows):
        assert ep.scene_id==scene and ep.object_category==row["object_category"]
        assert np.array_equal(ep.start_position,row["start_position"]) and np.array_equal(ep.start_rotation,row["start_rotation"])
        ep.episode_id=str(row["episode_id"]);ep.scene_dataset_config=str(scene_cfg)
    cfg=habitat.get_config("benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml",
       overrides=["habitat.simulator.navmesh_include_static_objects=true","habitat.environment.iterator_options.shuffle=false",
                  "habitat.simulator.scene_dataset="+str(scene_cfg)])
    h=cfg.habitat
    assert h.task.measurements.success.success_distance==.1 and h.environment.max_episode_steps==500
    assert h.task.measurements.distance_to_goal.distance_to=="VIEW_POINTS"
    rgb=h.simulator.agents.main_agent.sim_sensors.rgb_sensor
    hf=np.deg2rad(rgb.hfov)
    cam=(rgb.position[1],hf,2*np.arctan(np.tan(hf/2)*rgb.height/rgb.width))
    with read_write(cfg):h.simulator.agents.main_agent.sim_sensors={}
    def loader():
        return SceneRays(src/"assembled/scenes"/(scene+".glb"),src/"habitat/scenes"/(scene+".scene_instance.json"),maps/(scene+".json"))
    return dataset,cfg,maps,cam,capture_geometry(loader)


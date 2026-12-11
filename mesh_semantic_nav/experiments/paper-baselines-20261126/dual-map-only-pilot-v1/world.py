"""Simulator-side dataset setup. The independent policy process never imports this module."""
from pathlib import Path
import gzip
import json
import os
import sys
import numpy as np
import habitat
from habitat.config import read_write
from habitat.datasets.object_nav.object_nav_dataset import ObjectNavDatasetV1

ROOT = Path(__file__).resolve().parent
E = ROOT.parent
OLD = E / "mp3d-objectnav-transfer-v1"
sys.path[:0] = [str(E / "visibility-endpoint-v1"), str(E / "mp3d-multifloor-v1"), str(OLD)]


def setup(dataset, scene):
    freeze = E / "known-mesh-external-v1" / ("freeze-" + dataset + ".json")
    ids = json.loads(freeze.read_bytes())["pilot"][scene]
    overrides = ["habitat.environment.iterator_options.shuffle=false",
                 "habitat.simulator.habitat_sim_v0.gpu_device_id=" + os.environ["VIS_GPU"]]
    if dataset == "hssd":
        from evaluate import load_input
        ds, sc, maps, source = load_input("val", scene, set(ids))
        overrides += ["habitat.simulator.navmesh_include_static_objects=true",
                      "habitat.simulator.scene_dataset=" + str(sc)]
        config = "benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml"
        archive = E / "hssd-surface-transfer-v1"
    else:
        from geometry import F
        ds = ObjectNavDatasetV1()
        with gzip.open(OLD / "data/val/content" / (scene + ".json.gz"), "rt") as f:
            ds.from_json(f.read())
        for ep in ds.episodes:
            ep.scene_id = F["meshes"][scene]
        config = "benchmark/nav/objectnav/objectnav_mp3d.yaml"
        maps, source = OLD / "maps/known", None
        archive = E / "mp3d-multifloor-v1"
    lookup = {ep.episode_id: ep for ep in ds.episodes}
    ds.episodes = [lookup[i] for i in ids]
    cfg = habitat.get_config(config, overrides=overrides)
    h = cfg.habitat
    assert h.task.measurements.success.success_distance == .1
    assert h.task.measurements.distance_to_goal.distance_to == "VIEW_POINTS"
    assert h.environment.max_episode_steps == 500
    rgb = h.simulator.agents.main_agent.sim_sensors.rgb_sensor
    hfov = np.deg2rad(rgb.hfov)
    camera = [float(rgb.position[1]), hfov, 2*np.arctan(np.tan(hfov/2)*rgb.height/rgb.width)]
    with read_write(cfg):
        h.simulator.agents.main_agent.sim_sensors = {}
    return ds, cfg, maps, source, camera, archive


def rays(dataset, scene, source, maps):
    if dataset == "hssd":
        from mesh_views import SceneRays
        return SceneRays(source/"assembled/scenes"/(scene+".glb"),
                         source/"habitat/scenes"/(scene+".scene_instance.json"), maps/(scene+".json"))
    from geometry import rays as mp_rays
    return mp_rays(scene)

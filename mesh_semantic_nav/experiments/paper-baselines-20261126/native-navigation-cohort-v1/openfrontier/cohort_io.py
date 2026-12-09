"""Frozen data, simulator observations and original Habitat scoring. No map or policy imports."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import zipfile

from omegaconf import OmegaConf
import habitat
import habitat_sim
import numpy as np
from habitat.datasets.object_nav.object_nav_dataset import ObjectNavDatasetV1

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
F = json.loads((BASE / "mp3d-objectnav-transfer-v1/frozen/freeze.json").read_bytes())


def keys(data, phase):
    if data == "mp3d":
        return {s: list(map(str, ids)) for s, ids in F[phase].items()}
    if phase == "pilot":
        raw = (BASE / "frozen/smoke-ids.txt").read_bytes()
        manifest = json.loads((BASE / "frozen/freeze.json").read_bytes())
        assert hashlib.sha256(raw).hexdigest() == manifest["files_sha256"]["smoke-ids.txt"]
        rows = raw.decode().splitlines()
    else:
        with (BASE / "external-four-v1/results/paired-1248.csv").open(encoding="utf-8-sig") as stream:
            rows = [row["key"] for row in csv.DictReader(stream)]
    out = {}
    for row in rows:
        scene, episode = row.split("/")
        out.setdefault(scene, []).append(episode)
    assert len(set(rows)) == len(rows) == (12 if phase == "pilot" else 1248)
    return out


def scene_env(data, scene, ids, gpu):
    ds = ObjectNavDatasetV1()
    cfg_args = ["habitat.environment.iterator_options.shuffle=false",
                f"habitat.simulator.habitat_sim_v0.gpu_device_id={gpu}"]
    if data == "mp3d":
        filename = BASE / "mp3d-objectnav-transfer-v1/data/val/content" / (scene + ".json.gz")
        with gzip.open(filename, "rt") as stream:
            ds.from_json(stream.read())
        for ep in ds.episodes:
            ep.scene_id = F["meshes"][scene]
        config_name = "objectnav_mp3d.yaml"
    else:
        release = Path(os.environ["RELEASE"])
        with zipfile.ZipFile(release / "hssd/objectnav/objectnav_hssd-hab_v0.2.5.zip") as archive:
            ds.from_json(gzip.decompress(archive.read("val/content/" + scene + ".json.gz")).decode())
        sys.path.insert(0, str(BASE / "official-run"))
        from scene_scope import scoped_assets
        sc = scoped_assets(scene) / "hssd-hab.scene_dataset_config.json"
        for ep in ds.episodes:
            ep.scene_dataset_config = str(sc)
        cfg_args.extend(["habitat.simulator.navmesh_include_static_objects=true",
                         "habitat.simulator.scene_dataset=" + str(sc)])
        config_name = "hssd-200_objectnav_hssd-hab.yaml"
    by_id = {str(ep.episode_id): ep for ep in ds.episodes}
    ds.episodes = [by_id[i] for i in ids]
    cfg = habitat.get_config("benchmark/nav/objectnav/" + config_name, overrides=cfg_args)
    sensors = cfg.habitat.simulator.agents.main_agent.sim_sensors
    with habitat.config.read_write(cfg):
        if "depth_sensor" not in sensors:
            from habitat.config.default_structured_configs import HabitatSimDepthSensorConfig
            sensors.depth_sensor = OmegaConf.structured(HabitatSimDepthSensorConfig())
        # Registered metric depth with matching RGB intrinsics; frozen geometry/action/scoring left intact.
        for name in ("position", "orientation", "height", "width", "hfov"):
            setattr(sensors.depth_sensor, name, getattr(sensors.rgb_sensor, name))
        sensors.depth_sensor.normalize_depth = False
        sensors.depth_sensor.min_depth = 0.0
        sensors.depth_sensor.max_depth = 3.5
    assert cfg.habitat.task.measurements.success.success_distance == .1
    assert cfg.habitat.task.measurements.distance_to_goal.distance_to == "VIEW_POINTS"
    assert cfg.habitat.environment.max_episode_steps == 500
    return cfg, ds


def reset(env, ep, scene):
    key = scene + "/" + str(ep.episode_id)
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % (2 ** 31 - 1)
    env.current_episode = ep
    env.seed(seed)
    obs = env.reset()
    assert str(env.current_episode.episode_id) == str(ep.episode_id)
    pos = np.asarray(env.sim.get_agent_state().position)
    assert np.linalg.norm(pos - ep.start_position) < .01
    assert obs["rgb"].shape[:2] == obs["depth"].shape[:2]
    assert np.isfinite(obs["depth"]).all()
    assert env.sim.pathfinder.is_loaded
    return key, obs


def store(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = path.with_suffix(".tmp")
    t.write_text(json.dumps(obj, indent=2, allow_nan=False))
    t.replace(path)


def sensor_check(data, gpu):
    pilot, full = keys(data, "pilot"), keys(data, "full")
    assert sum(map(len, pilot.values())) == 12
    assert sum(map(len, full.values())) == (2195 if data == "mp3d" else 1248)
    records = []
    for scene, ids in pilot.items():
        assert set(ids) <= set(full[scene])
        cfg, ds = scene_env(data, scene, ids, gpu)
        with habitat.Env(config=cfg, dataset=ds) as env:
            for ep in ds.episodes:
                key, obs = reset(env, ep, scene)
                metrics = env.get_metrics()
                dist = float(metrics["distance_to_goal"])
                r = dict(key=key, goal=ep.object_category, rgb_shape=list(obs["rgb"].shape),
                         rgb_sha256=hashlib.sha256(obs["rgb"].tobytes()).hexdigest(),
                         depth_shape=list(obs["depth"].shape),
                         depth_min_max=[float(obs["depth"].min()), float(obs["depth"].max())],
                         depth_sha256=hashlib.sha256(obs["depth"].tobytes()).hexdigest(),
                         scorer_initial_m=dist if math.isfinite(dist) else None)
                records.append(r)
                print("reset_only", key, flush=True)
    store(HERE / "sensor-scorer-preflight" / (data + ".json"), dict(
          habitat_sim=habitat_sim.__version__, official_scoring="VIEW_POINTS < 0.1m and STOP; 500 steps",
          pilot=len(records), full=sum(map(len, full.values())), native_episodes_run=0, records=records))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["mp3d", "hssd"])
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()
    sensor_check(args.dataset, args.gpu)

"""Frozen-input scorer. VLFM receives only public category and online RGB-D/pose observations."""
import argparse
import fcntl
import gzip
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import habitat
import habitat_sim
import numpy as np
import torch
from habitat.config import read_write
from habitat.config.default_structured_configs import CompassSensorConfig, GPSSensorConfig, HeadingSensorConfig
from habitat.datasets.object_nav.object_nav_dataset import ObjectNavDatasetV1
from omegaconf import OmegaConf

P = Path(__file__).resolve().parent
E = P.parents[1]
F_MP = E / "mp3d-objectnav-transfer-v1"
sys.path.insert(0, str(E / "official-run"))
from paired_eval import read_episodes
from scene_scope import scoped_assets

ACTION_NAMES = ["stop", "move_forward", "turn_left", "turn_right"]
HSSD_CATS = {"chair": 0, "bed": 1, "potted_plant": 2, "toilet": 3, "tv": 4, "couch": 5}
SENSORS = ("rgb", "depth", "gps", "compass", "heading", "objectgoal")

def finite(v):
    return float(v) if math.isfinite(float(v)) else None

def write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, allow_nan=False))
    tmp.replace(path)

def frozen(dataset, phase):
    if dataset == "mp3d":
        return json.loads((F_MP / "frozen/freeze.json").read_bytes())[phase]
    if phase == "pilot":
        records = (E / "frozen/smoke-ids.txt").read_text().splitlines()
        keys = [k.split("/") for k in records]
    else:
        lines = (E / "frozen/policy-inputs.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in lines]
        keys = [(str(r["scene"]), str(r["episode"])) for r in rows]
    sets = {}
    for scene, ep in keys:
        sets.setdefault(scene, []).append(ep)
    return sets

def dataset_config(dataset, scene, ids):
    opts = ["habitat.environment.iterator_options.shuffle=false","habitat.simulator.habitat_sim_v0.gpu_device_id=0"]
    if dataset == "mp3d":
        with gzip.open(F_MP / "data/val/content" / (scene + ".json.gz"), "rt") as f:
            data = f.read()
        ds = ObjectNavDatasetV1()
        ds.from_json(data)
        mesh = json.loads((F_MP / "frozen/freeze.json").read_bytes())["meshes"][scene]
        for ep in ds.episodes:
            ep.scene_id = mesh
        yaml = "objectnav_mp3d.yaml"
    else:
        manifest = json.loads((E / "frozen/freeze.json").read_bytes())
        assets = E / "pilot-data/scene_datasets/hssd-hab" if scene in manifest["smoke_scenes"] else scoped_assets(scene)
        args = SimpleNamespace(scene=scene, assets=assets, split="full", only=None)
        ds, sc = read_episodes(E, Path(os.environ["RELEASE"]), args)
        yaml = "hssd-200_objectnav_hssd-hab.yaml"
        opts += ["habitat.simulator.navmesh_include_static_objects=true","habitat.simulator.scene_dataset=" + str(sc)]
    by_id = {str(e.episode_id): e for e in ds.episodes}
    ds.episodes = [by_id[i] for i in ids]
    cfg = habitat.get_config("benchmark/nav/objectnav/" + yaml, overrides=opts)
    with read_write(cfg):
        for key, cls in (("gps_sensor",GPSSensorConfig),("compass_sensor",CompassSensorConfig),("heading_sensor", HeadingSensorConfig)):
            if key not in cfg.habitat.task.lab_sensors:
                cfg.habitat.task.lab_sensors[key] = cls()
    assert habitat_sim.__version__ == "0.2.5"
    assert cfg.habitat.task.measurements.distance_to_goal.distance_to == "VIEW_POINTS"
    assert cfg.habitat.task.measurements.success.success_distance == .1
    assert cfg.habitat.environment.max_episode_steps == 500
    return ds, cfg

def load_actor(cfg, dataset):
    from vlfm.policy.habitat_policies import HabitatITMPolicyV2, VLFMPolicyConfig
    obj = VLFMPolicyConfig()
    params = {k: getattr(obj, k) for k in obj.kwaarg_names}
    sensors = cfg.habitat.simulator.agents.main_agent.sim_sensors
    params.update(dataset_type="mp3d" if dataset == "mp3d" else "hm3d", visualize=False,
        camera_height=sensors.rgb_sensor.position[1],min_depth=sensors.depth_sensor.min_depth,
        max_depth=sensors.depth_sensor.max_depth,camera_fov=sensors.depth_sensor.hfov,image_width=sensors.depth_sensor.width)
    return HabitatITMPolicyV2(**params)

def scene_run(args, scene, ids):
    ds, cfg = dataset_config(args.dataset, scene, ids)
    directory = P / ("input-audit" if args.inputs_only else "episodes") / args.dataset / scene
    directory.mkdir(parents=True, exist_ok=True)
    document = OmegaConf.to_yaml(cfg)
    cfgfile = directory / "config.yaml"
    if cfgfile.exists():
        assert cfgfile.read_text() == document
    else:
        cfgfile.write_text(document)
    with habitat.Env(config=cfg,dataset=ds) as env:
        assert list(env.task.actions)[:4] == ACTION_NAMES
        actor = None
        for ep in ds.episodes:
            dest = directory / (ep.episode_id + ".json")
            key = scene + "/" + ep.episode_id
            if dest.exists():
                continue
            seed = int(hashlib.sha256(key.encode()).hexdigest()[:8],16) % (2**31-1)
            env.current_episode = ep
            env.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            obs = env.reset()
            initial = finite(env.get_metrics()["distance_to_goal"])
            p = np.array(env.sim.get_agent_state().position)
            assert np.linalg.norm(p - ep.start_position) < .01
            assert all(k in obs for k in SENSORS), sorted(obs)
            category = HSSD_CATS[ep.object_category] if args.dataset == "hssd" else int(np.asarray(obs["objectgoal"]).item())
            row = dict(key=key, category=ep.object_category, author_category=category, seed=seed,
                method="VLFM-HabitatITMPolicyV2", initial_m=initial,
                input_dimensions={k:list(np.shape(obs[k])) for k in SENSORS})
            if args.inputs_only:
                write(dest, dict(row, input_reset_verified=True))
                print("INPUT",key,row["input_dimensions"],flush=True)
                continue
            if actor is None:
                actor = load_actor(cfg, args.dataset)
            from habitat_baselines.common.tensor_dict import TensorDict
            actions, xyz = [], [p.tolist()]
            length = 0.
            started = time.monotonic()
            with torch.inference_mode():
                while not env.episode_over:
                    policy_input = {k: torch.as_tensor(np.asarray(obs[k]).copy(),device="cuda").unsqueeze(0) for k in SENSORS}
                    policy_input["objectgoal"] = torch.tensor([[category]],device="cuda")
                    decision = actor.act(TensorDict.from_tree(policy_input), None, None,
                        torch.tensor([[bool(actions)]],device="cuda"),deterministic=True)
                    action = ACTION_NAMES[int(decision.actions.item())]
                    obs = env.step(action)
                    q = np.array(env.sim.get_agent_state().position)
                    length += float(np.linalg.norm(q-p))
                    xyz.append(q.tolist())
                    p = q
                    actions.append(action)
            met = env.get_metrics()
            success, spl, final = int(met["success"]), finite(met["spl"]), finite(met["distance_to_goal"])
            assert success == int(actions[-1] == "stop" and final is not None and final < .1)
            if initial is not None and initial > 0:
                assert abs(spl - success*initial/max(length,initial)) < 1e-4
            write(dest, dict(row, success=success,spl=spl,final_m=final,length_m=length,
                actions=actions,positions=xyz,steps=len(actions),seconds=time.monotonic()-started))
            print("SCORED",key,success,spl,flush=True)

def main():
    a = argparse.ArgumentParser()
    a.add_argument("dataset",choices=["hssd","mp3d"])
    a.add_argument("phase",choices=["pilot","full"])
    a.add_argument("--inputs-only",action="store_true")
    a.add_argument("--scene")
    args = a.parse_args()
    selection = frozen(args.dataset,args.phase)
    assert sum(map(len,selection.values())) == (12 if args.phase=="pilot" else {"hssd":1248,"mp3d":2195}[args.dataset])
    if args.phase == "full":
        for scene, ids in frozen(args.dataset,"pilot").items():
            for i in ids:
                r = json.loads((P / "episodes" / args.dataset / scene / (i+".json")).read_bytes())
                assert r["key"] == scene+"/"+i and r["success"] in (0,1) and r["actions"]
    for scene, ids in selection.items():
        if args.scene and args.scene != scene:
            continue
        lock = P / "locks" / (args.dataset+"-"+scene+("-audit" if args.inputs_only else "-eval")+".lock")
        lock.parent.mkdir(parents=True,exist_ok=True)
        with lock.open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            scene_run(args,scene,ids)

if __name__ == "__main__":
    main()

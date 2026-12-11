"""Paired Habitat 0.2.5 ObjectNav evaluation on the original validation episodes."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import time
import zipfile

import numpy as np
import torch
import habitat
import habitat_sim
from habitat.datasets.object_nav.object_nav_dataset import ObjectNavDatasetV1
from omegaconf import OmegaConf


def experiment_args():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["official", "dual"], required=True)
    p.add_argument("--split", choices=["pilot", "full"], default="pilot")
    p.add_argument("--scene", required=True)
    p.add_argument("--only")
    p.add_argument("--gpu", default=1, type=int)
    p.add_argument("--assets", type=Path)
    p.add_argument("--maps", type=Path)
    return p.parse_args()


def read_episodes(root, release, args):
    frozen = root / "frozen"
    keys = (frozen / "smoke-ids.txt").read_bytes()
    manifest = json.loads((frozen / "freeze.json").read_bytes())
    assert hashlib.sha256(keys).hexdigest() == manifest["files_sha256"]["smoke-ids.txt"]
    archive = release / "hssd/objectnav/objectnav_hssd-hab_v0.2.5.zip"
    with zipfile.ZipFile(archive) as z:
        raw = gzip.decompress(z.read("val/content/" + args.scene + ".json.gz"))
    ds = ObjectNavDatasetV1()
    ds.from_json(raw.decode())
    originals = json.loads(raw)["episodes"]
    assert [str(x["episode_id"]) for x in originals] == [e.episode_id for e in ds.episodes]
    allowed = set(keys.decode().splitlines())
    ds.episodes = [e for e in ds.episodes
                   if (args.split == "full" or e.scene_id + "/" + e.episode_id in allowed)
                   and (args.only is None or e.episode_id == args.only)]
    if not ds.episodes:
        raise ValueError("No selected episodes")
    scene_config = args.assets / "hssd-hab.scene_dataset_config.json"
    if not scene_config.is_file():
        raise FileNotFoundError(scene_config)
    for episode in ds.episodes:
        assert episode.scene_id == args.scene
        episode.scene_dataset_config = str(scene_config)
    return ds, scene_config


def main():
    args = experiment_args()
    root = Path(os.environ["E"])
    release = Path(os.environ["RELEASE"])
    if args.assets is None:
        args.assets = root / "pilot-data/scene_datasets/hssd-hab"
    assert habitat_sim.__version__ == "0.2.5", habitat_sim.__version__
    ds, scene_config = read_episodes(root, release, args)
    cfg = habitat.get_config("benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml",
        overrides=["habitat.simulator.navmesh_include_static_objects=true",
                   "habitat.environment.iterator_options.shuffle=false",
                   "habitat.simulator.scene_dataset=" + str(scene_config),
                   "habitat.simulator.habitat_sim_v0.gpu_device_id=" + str(args.gpu)])
    assert cfg.habitat.environment.max_episode_steps == 500
    assert cfg.habitat.task.measurements.success.success_distance == 0.1
    assert cfg.habitat.task.measurements.distance_to_goal.distance_to == "VIEW_POINTS"
    folder = root / "official-run/paired-v1" / args.split / args.method / args.scene
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text(OmegaConf.to_yaml(cfg))
    print("Initializing", args.method, args.scene, flush=True)
    with habitat.Env(config=cfg, dataset=ds) as env:
        names = list(env.task.actions)
        assert names[:4] == ["stop", "move_forward", "turn_left", "turn_right"], names
        actor = None
        for episode in ds.episodes:
            dest = folder / (episode.episode_id + ".json")
            if dest.exists():
                continue
            key = args.scene + "/" + episode.episode_id
            seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % (2**31-1)
            env.current_episode = episode
            env.seed(seed)
            obs = env.reset()
            assert env.current_episode.episode_id == episode.episode_id
            assert env.sim.pathfinder.is_loaded
            pos = np.array(env.sim.get_agent_state().position)
            assert np.linalg.norm(pos - episode.start_position) < .01
            initial = float(env.get_metrics()["distance_to_goal"])
            if not math.isfinite(initial) or initial <= 0:
                raise RuntimeError(f"Invalid initial geodesic {key}: {initial}")
            if args.method == "official":
                if actor is None:
                    from hssd_actor import OfficialActor
                    actor = OfficialActor(cfg, env, torch.device("cuda", args.gpu))
                actor.reset()
            else:
                from dual_map.hssd_policy import DualMapPolicy
                opts = {} if args.maps is None else {"maps": args.maps}
                actor = DualMapPolicy(env.sim, args.scene, episode.object_category,
                                      step_m=cfg.habitat.simulator.forward_step_size,
                                      turn_deg=cfg.habitat.simulator.turn_angle, **opts)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            path = [pos.tolist()]
            actions = []
            distance = 0.
            t0 = time.perf_counter()
            with torch.inference_mode():
                while not env.episode_over:
                    name = names[int(actor.act(obs))] if args.method == "official" else actor.act().lower()
                    obs = env.step(name)
                    current = np.array(env.sim.get_agent_state().position)
                    distance += float(np.linalg.norm(current-pos))
                    path.append(current.tolist())
                    actions.append(name)
                    pos = current
            metrics = env.get_metrics()
            success, spl = float(metrics["success"]), float(metrics["spl"])
            assert abs(spl - success * initial / max(initial, distance)) < 1e-4
            final = float(metrics["distance_to_goal"])
            assert success == float(actions[-1] == "stop" and final < .1)
            record = dict(key=key, method=args.method, category=episode.object_category, seed=seed,
                          success=success, spl=spl, initial_geodesic=initial, final_geodesic=final,
                          archive_geodesic=episode.info["geodesic_distance"], length_m=distance,
                          steps=len(actions), last_action=actions[-1], seconds=time.perf_counter()-t0,
                          stop_reason=getattr(actor,"stop_reason",None),
                          raw_sensors={k:list(np.asarray(v).shape) for k,v in obs.items()},
                          actions=actions, positions=path)
            temp = dest.with_suffix(".tmp")
            temp.write_text(json.dumps(record, allow_nan=False))
            temp.replace(dest)
            print(key, success, round(spl,4), len(actions), round(final,3), flush=True)


if __name__ == "__main__":
    main()

"""Conditional OpenFrontier evaluation with first-party navigation and private local model services."""
import argparse
import gc
import ipaddress
import math
import os
from pathlib import Path
import random
import socket
import sys
import time
from types import SimpleNamespace

import habitat
import numpy as np
import torch
import yaml

from cohort_io import HERE, keys, reset, scene_env, store
W = Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier")
REPO = W / "OpenFrontier-main"


def local_only(event, args):
    if event == "socket.connect":
        address = args[1]
        if isinstance(address, tuple):
            host = address[0]
            if host == "localhost":
                return
            if not ipaddress.ip_address(host).is_loopback:
                raise PermissionError("External network access is disabled for navigation.")


class EpisodeEnded(Exception):
    pass


class EpisodeInput:
    def __init__(self, env, category):
        self._env = env
        self.sim = env.sim
        # The released agent accepts this field; hide scorer-owned goal locations and viewpoints.
        self.current_episode = SimpleNamespace(goals=[SimpleNamespace(object_category=category)])
        self.actions = []
        self.positions = [self.pos()]
        self.names = list(env.task.actions)

    def pos(self):
        return np.asarray(self.sim.get_agent_state().position).tolist()

    def step(self, action):
        if self._env.episode_over:
            raise EpisodeEnded()
        if isinstance(action, str):
            name = action.lower()
        else:
            name = self.names[int(action)]
        out = self._env.step(action)
        self.actions.append(name)
        self.positions.append(self.pos())
        return out


def metric(v):
    return float(v) if math.isfinite(float(v)) else None


def main(args):
    import json
    from hashlib import sha256
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"
    sys.addaudithook(local_only)
    pilot = keys(args.data, "pilot")
    outdir = HERE / "native-results" / args.data
    if args.phase == "full":
        for s, episodes in pilot.items():
            for i in episodes:
                rec = json.loads((outdir/"pilot"/s/(i+".json")).read_text())
                if rec["run_state"] != "completed" or not rec["actions"]:
                    raise ValueError("Native pilot incomplete: " + rec["key"])
    for port, service, filename, model in ((12184, "SAM3","sam3","sam3"), (12185, "InternVL3-2B","vlm","internvl")):
        stamp = HERE / "service-state" / (filename+".json")
        if not stamp.is_file():
            raise RuntimeError(f"Local {service} has no verified model session, no policy episode started")
        state = json.loads(stamp.read_text())
        proc = Path("/proc") / str(state["pid"])
        if (proc.stat().st_uid != os.getuid() or state["port"]!=port or state["service"]!=filename
                or state["model"]!=model or state["start_ticks"]!=
                (proc/"stat").read_text().rsplit(")",1)[1].split()[19]):
            raise RuntimeError(f"Stale {service} session")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2):
                pass
        except OSError as exc:
            raise RuntimeError(f"{service} local service unavailable on 127.0.0.1:{port}, no policy episodes started") from exc

    from inference_imports import load_baselines
    load_baselines()
    from nav.pointnav_agent import PointnavAgent
    from planner.pointnav_planner import PointnavPlanner
    config = yaml.safe_load((REPO/"config/navigation.yaml").read_text())
    config.update(segmentation_source="sam3", probabilities_source="InternVL3-2B",
                  detection_source="InternVL3-2B", pointnav_weights_path=str(W/"assets/pointnav_weights.pth"))
    config_path = HERE/"openfrontier-local.yaml"
    if config_path.exists() and yaml.safe_load(config_path.read_text()) != config:
        raise RuntimeError("Frozen OpenFrontier local config mismatch")
    if not config_path.exists():
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    author_args = SimpleNamespace(config=str(config_path), max_steps=500, max_time=3600,
        vis_graph=False, save_images=False, unet_weight=W/"assets/rgbd_11cls.pth", log_level=20)
    for scene, ids in keys(args.data, args.phase).items():
        if args.scene and args.scene != scene:
            continue
        cfg, ds = scene_env(args.data, scene, ids, 0)
        with habitat.Env(config=cfg, dataset=ds) as env:
            for episode in ds.episodes:
                dest = outdir / args.phase / scene / (str(episode.episode_id)+".json")
                if dest.is_file() and json.loads(dest.read_text())["run_state"] == "completed":
                    continue
                key, obs = reset(env, episode, scene)
                begin = time.perf_counter()
                initial = metric(env.get_metrics()["distance_to_goal"])
                ep = EpisodeInput(env, episode.object_category)
                record = dict(key=key, category=episode.object_category, method="OpenFrontier-SAM3-InternVL3-2B",
                              habitat_sim="0.2.5", init_geodesic=initial, actions=ep.actions, positions=ep.positions)
                seed = int(sha256(key.encode()).hexdigest()[:8],16)%(2**31-1)
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                temp = W/"native-logs"/args.data/args.phase/scene/str(episode.episode_id)
                temp.mkdir(exist_ok=True,parents=True)
                reason = "environment_complete"
                try:
                    with torch.inference_mode():
                        actor = PointnavAgent(ep, author_args, save_dir=temp, openfrontier_config=config,
                                              habitat_config=cfg,scene=scene)
                        assert isinstance(actor.planner, PointnavPlanner)
                        try:
                            actor.setup_system()
                            actor.initialize()
                            while not env.episode_over and actor.navigation_steps <= 500:
                                go, reason = actor.navigation(save_images=False)
                                if not go and not env.episode_over:
                                    ep.step(0)
                        except EpisodeEnded:
                            if not env.episode_over:
                                raise
                    if not env.episode_over or not ep.actions or len(ep.actions)>500:
                        raise RuntimeError("Native loop did not reach a scored terminal state")
                    m = env.get_metrics()
                    dists = np.linalg.norm(np.diff(ep.positions,axis=0),axis=1)
                    sr, spl = float(m["success"]), metric(m["spl"])
                    final = metric(m["distance_to_goal"])
                    assert sr == int(ep.actions[-1] == "stop" and final is not None and final < .1)
                    if initial is not None and initial>0 and spl is not None:
                        assert abs(spl - sr*initial/max(initial,float(dists.sum())))<1e-4
                    record.update(run_state="completed",success=sr,spl=spl,final_geodesic=final,
                                  path_length=float(dists.sum()),seconds=time.perf_counter()-begin,
                                  seed=seed,stop_reason=str(reason))
                    store(dest,record)
                    print("completed",key,sr,spl,flush=True)
                    del actor
                    gc.collect()
                except Exception as err:
                    record.update(run_state="error",error=repr(err),seconds=time.perf_counter()-begin)
                    store(dest.with_suffix(".error.json"),record)
                    raise


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",choices=["hssd","mp3d"])
    p.add_argument("phase",choices=["pilot","full"])
    p.add_argument("--scene")
    main(p.parse_args())

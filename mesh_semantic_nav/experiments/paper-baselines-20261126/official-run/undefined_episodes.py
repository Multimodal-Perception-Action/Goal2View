"""Run even disconnected official starts, keeping undefined native distances/SPL explicit."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import habitat
import numpy as np
import torch
from paired_eval import read_episodes
from scene_scope import scoped_assets


def numeric(value):
    return float(value) if math.isfinite(value) else None


def main():
    p=argparse.ArgumentParser()
    p.add_argument("scene")
    p.add_argument("--method",choices=["dual","official"],required=True)
    p.add_argument("--gpu",type=int,default=1)
    args=p.parse_args()
    exp=Path(os.environ["E"])
    audits=exp/"official-run/input-audit"/args.scene
    rows=json.loads((audits/"benchmark-static.json").read_bytes())
    ids={r["id"] for r in rows if r["runtime"] is None or r["runtime"]<=0}
    if not ids:
        return
    select=SimpleNamespace(scene=args.scene,split="full",only=None,assets=scoped_assets(args.scene))
    ds,config=read_episodes(exp,Path(os.environ["RELEASE"]),select)
    ds.episodes=[e for e in ds.episodes if e.episode_id in ids]
    assert len(ds.episodes)==len(ids)
    cfg=habitat.get_config("benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml",overrides=[
        "habitat.simulator.navmesh_include_static_objects=true",
        "habitat.environment.iterator_options.shuffle=false","habitat.simulator.scene_dataset="+str(config),
        "habitat.simulator.habitat_sim_v0.gpu_device_id="+str(args.gpu)])
    output=audits/"undefined-runs"/args.method
    output.mkdir(parents=True,exist_ok=True)
    with habitat.Env(config=cfg,dataset=ds) as env:
        names=list(env.task.actions)
        actor=None
        for episode in ds.episodes:
            file=output/(episode.episode_id+".json")
            if file.exists():
                continue
            key=args.scene+"/"+episode.episode_id
            seed=int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%(2**31-1)
            env.current_episode=episode
            env.seed(seed)
            obs=env.reset()
            pos=np.array(env.sim.get_agent_state().position)
            assert np.linalg.norm(pos-episode.start_position)<.01
            initial=float(env.get_metrics()["distance_to_goal"])
            assert not math.isfinite(initial) or initial<=0
            if args.method=="official":
                from hssd_actor import OfficialActor
                if actor is None:
                    actor=OfficialActor(cfg,env,torch.device("cuda",args.gpu))
                actor.reset()
            else:
                from dual_map.hssd_policy import DualMapPolicy
                actor=DualMapPolicy(env.sim,args.scene,episode.object_category,
                    step_m=cfg.habitat.simulator.forward_step_size,
                    turn_deg=cfg.habitat.simulator.turn_angle,
                    maps=exp/"dual_map/full_semantic_maps_v1")
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            path=[pos.tolist()]
            acts=[]
            with torch.inference_mode():
                while not env.episode_over:
                    name=names[int(actor.act(obs))] if args.method=="official" else actor.act().lower()
                    obs=env.step(name)
                    acts.append(name)
                    path.append(env.sim.get_agent_state().position.tolist())
            metrics=env.get_metrics()
            row=dict(key=key,category=episode.object_category,method=args.method,seed=seed,
                     status="native_initial_distance_undefined",initial_geodesic=numeric(initial),
                     archive_geodesic=episode.info["geodesic_distance"],
                     final_geodesic=numeric(metrics["distance_to_goal"]),
                     success=numeric(metrics["success"]),spl=numeric(metrics["spl"]),
                     steps=len(acts),last_action=acts[-1],actions=acts,positions=path)
            tmp=file.with_suffix(".tmp")
            tmp.write_text(json.dumps(row,allow_nan=False))
            tmp.replace(file)
            print(key,args.method,row["success"],row["spl"],len(acts),flush=True)


if __name__=="__main__":
    main()

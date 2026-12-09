"""Execute and retain independent Habitat action trajectories for the no-link control."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace
import habitat
import habitat_sim
import numpy as np
from paired_eval import read_episodes
from scene_scope import scoped_assets
from unlinked_policy import UnlinkedPolicy


def finite(x):
    return float(x) if math.isfinite(x) else None


def main():
    p=argparse.ArgumentParser()
    p.add_argument("scene")
    p.add_argument("--split",choices=["pilot","full"],required=True)
    args=p.parse_args()
    root=Path(os.environ["E"])
    pilots=json.loads((root/"frozen/freeze.json").read_bytes())["smoke_scenes"]
    assets=(root/"pilot-data/scene_datasets/hssd-hab" if args.scene in pilots else scoped_assets(args.scene))
    sel=SimpleNamespace(scene=args.scene,split=args.split,only=None,assets=assets)
    ds, native_config=read_episodes(root,Path(os.environ["RELEASE"]),sel)
    assert habitat_sim.__version__=="0.2.5"
    cfg=habitat.get_config("benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml",overrides=[
        "habitat.simulator.navmesh_include_static_objects=true","habitat.environment.iterator_options.shuffle=false",
        "habitat.simulator.scene_dataset="+str(native_config),"habitat.simulator.habitat_sim_v0.gpu_device_id=1"])
    assert cfg.habitat.task.measurements.success.success_distance==.1 and cfg.habitat.environment.max_episode_steps==500
    folder=root/"official-run/association-ablation-v1"/args.split/args.scene
    folder.mkdir(parents=True,exist_ok=True)
    maps=root/"dual_map/full_semantic_maps_v1"
    digest={ext:hashlib.sha256((maps/(args.scene+ext)).read_bytes()).hexdigest() for ext in [".json",".npz"]}
    if all((folder/(ep.episode_id+".json")).exists() for ep in ds.episodes):
        return
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            out=folder/(ep.episode_id+".json")
            if out.exists():
                continue
            key=args.scene+"/"+ep.episode_id
            seed=int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%(2**31-1)
            env.current_episode=ep
            env.seed(seed)
            env.reset()
            prev=np.array(env.sim.get_agent_state().position)
            assert np.linalg.norm(prev-ep.start_position)<.01
            initial=float(env.get_metrics()["distance_to_goal"])
            actor=UnlinkedPolicy(env.sim,args.scene,ep.object_category,maps=maps,
                step_m=cfg.habitat.simulator.forward_step_size,turn_deg=cfg.habitat.simulator.turn_angle)
            actions=[]
            positions=[prev.tolist()]
            length=0.
            t=time.perf_counter()
            while not env.episode_over:
                action=actor.act().lower()
                env.step(action)
                actions.append(action)
                pos=np.asarray(env.sim.get_agent_state().position)
                length+=float(np.linalg.norm(pos-prev))
                positions.append(pos.tolist())
                prev=pos
            metrics=env.get_metrics()
            success,spl,final=map(float,(metrics["success"],metrics["spl"],metrics["distance_to_goal"]))
            assert success==float(actions[-1]=="stop" and final<.1)
            if math.isfinite(initial) and initial>0:
                assert abs(spl-success*initial/max(initial,length))<1e-4
            row=dict(key=key,method="association_off",seed=seed,category=ep.object_category,
                     map_sha256=digest,initial_geodesic=finite(initial),final_geodesic=finite(final),
                     success=success,spl=finite(spl),length_m=length,steps=len(actions),
                     last_action=actions[-1],actions=actions,positions=positions,
                     stop_reason=actor.stop_reason,seconds=time.perf_counter()-t)
            tmp=out.with_suffix(".tmp")
            tmp.write_text(json.dumps(row,allow_nan=False));tmp.replace(out)
            print(key,success,finite(spl),len(actions),flush=True)


if __name__=="__main__":
    main()

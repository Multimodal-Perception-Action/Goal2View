"""Check that disabling the stored cross-map links changes storage but preserves legal cells."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import habitat
import numpy as np
from paired_eval import read_episodes
from dual_map.hssd_policy import DualMapPolicy
from unlinked_policy import UnlinkedPolicy


def main():
    root=Path(os.environ["E"])
    output=[]
    scenes=json.loads((root/"frozen/freeze.json").read_bytes())["smoke_scenes"]
    for scene in scenes:
        args=SimpleNamespace(scene=scene, split="pilot",only=None,assets=root/"pilot-data/scene_datasets/hssd-hab")
        ds,sc=read_episodes(root,Path(os.environ["RELEASE"]),args)
        cfg=habitat.get_config("benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml",overrides=[
            "habitat.simulator.navmesh_include_static_objects=true","habitat.environment.iterator_options.shuffle=false",
            "habitat.simulator.scene_dataset="+str(sc),"habitat.simulator.habitat_sim_v0.gpu_device_id=1"])
        with habitat.Env(config=cfg,dataset=ds) as env:
            for ep in ds.episodes:
                env.current_episode=ep
                env.reset()
                params=dict(step_m=cfg.habitat.simulator.forward_step_size,turn_deg=cfg.habitat.simulator.turn_angle,
                            maps=root/"dual_map/full_semantic_maps_v1")
                linked=DualMapPolicy(env.sim,scene,ep.object_category,**params)
                unlinked=UnlinkedPolicy(env.sim,scene,ep.object_category,**params)
                pos=env.sim.get_agent_state().position
                linked.snapshot(pos)
                unlinked.snapshot(pos)
                assert np.array_equal(linked.free,unlinked.free)
                legal=unlinked.target & unlinked.free
                different=int(np.count_nonzero(legal!=linked.target))
                assert different==0
                output.append(dict(key=scene+"/"+ep.episode_id,category=ep.object_category,
                    raw_semantic_cells=int(unlinked.target.semantic.sum()),legal_cells=int(legal.sum()),
                    changed_legal_cells=different,cell_instance_link_slots=linked.owner.size,
                    occupied_link_slots=int((linked.owner>=0).sum()),unlinked_owner_slots=0))
    path=root/"official-run/association-ablation-v1/pilot-mask-audit.json"
    path.write_text(json.dumps(output,indent=2))
    print(len(output),sum(x["raw_semantic_cells"] for x in output),sum(x["legal_cells"] for x in output))


if __name__=="__main__":
    main()

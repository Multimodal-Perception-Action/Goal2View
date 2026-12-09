"""Fix mapping cameras from the HSSD navigation mesh without opening an evaluation episode."""
import argparse
import json
from pathlib import Path

import habitat_sim
import numpy as np


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("scenes", nargs="+")
    p.add_argument("--locations", default=4, type=int)
    p.add_argument("--gpu", default=1, type=int)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for scene in args.scenes:
        destination = args.output / (scene + ".json")
        if destination.exists():
            raise FileExistsError(destination)
        cfg = habitat_sim.SimulatorConfiguration()
        cfg.scene_dataset_config_file = str(args.assets / "hssd-hab.scene_dataset_config.json")
        cfg.scene_id = str(args.assets / "scenes" / (scene + ".scene_instance.json"))
        cfg.create_renderer = True
        cfg.enable_physics = False
        cfg.gpu_device_id = args.gpu
        cfg.load_semantic_mesh = False
        agent = habitat_sim.agent.AgentConfiguration()
        agent.height, agent.radius = 0.88, 0.18
        sensor = habitat_sim.CameraSensorSpec()
        sensor.uuid, sensor.sensor_type, sensor.resolution = "depth", habitat_sim.SensorType.DEPTH, [16, 16]
        agent.sensor_specifications = [sensor]
        with habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent])) as sim:
            nav = habitat_sim.NavMeshSettings()
            nav.set_defaults()
            nav.agent_radius, nav.agent_height = agent.radius, agent.height
            if hasattr(nav, "include_static_objects"):
                nav.include_static_objects = True
            try:
                ok = sim.recompute_navmesh(sim.pathfinder, nav, include_static_objects=True)
            except TypeError:
                ok = sim.recompute_navmesh(sim.pathfinder, nav)
            if not ok:
                raise ValueError(scene)
            pf = sim.pathfinder
            pf.seed(119)
            points = np.array([pf.get_random_navigable_point() for _ in range(256)])
            points = points[np.isfinite(points).all(1)]
            first = int(np.argmin(np.linalg.norm(points - np.median(points, axis=0), axis=1)))
            selected = [first]
            dist = np.linalg.norm(points - points[first], axis=1)
            for _ in range(1, args.locations):
                nxt = int(np.argmax(dist))
                selected.append(nxt)
                dist = np.minimum(dist, np.linalg.norm(points - points[nxt], axis=1))
            positions = points[selected]
            if not all(pf.is_navigable(x) for x in positions):
                raise ValueError("Viewpoint outside native free space")
            if not pf.save_nav_mesh(str(args.output / (scene + ".navmesh"))):
                raise RuntimeError("Failed to save traversal mesh")
            result = dict(scene=scene, positions=positions.tolist(), agent_radius_m=agent.radius,
                          agent_height_m=agent.height, navmesh_area_m2=float(pf.navigable_area),
                          native_version=str(habitat_sim.__version__), selection_seed=119, sample_size=len(points))
            destination.write_text(json.dumps(result, indent=2))
            print(scene, len(positions), pf.navigable_area, flush=True)


if __name__ == "__main__":
    main()

"""Same frozen MP3D Surface/Navigator, using HSSD geometry and its original scorer."""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
E = OUT.parent
sys.path[:0] = [str(E / "visibility-endpoint-v1"), str(E / "mp3d-multifloor-v1")]
from evaluate import SceneRays, finite, habitat, habitat_sim, load_input
from habitat.config import read_write
from nav3d import Navigator
from surface import Surface


def run(scene, phase):
    expected = {json.loads(line)["key"] for line in
                (E / "frozen/policy-inputs.jsonl").read_text().splitlines()}
    if phase == "pilot":
        expected &= set((E / "frozen/smoke-ids.txt").read_text().splitlines())
    ids = {key.split("/")[1] for key in expected if key.split("/")[0] == scene}
    output = OUT / "runs" / scene
    output.mkdir(parents=True, exist_ok=True)
    todo = {i for i in ids if not (output / (i + ".json")).exists()}
    if not todo:
        return
    ds, config_path, maps, source = load_input("val", scene, ids)
    ds.episodes = [ep for ep in ds.episodes if ep.episode_id in todo]
    assert {ep.episode_id for ep in ds.episodes} == todo
    assert habitat_sim.__version__ == "0.2.5"
    cfg = habitat.get_config("benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml", overrides=[
        "habitat.simulator.navmesh_include_static_objects=true",
        "habitat.environment.iterator_options.shuffle=false",
        "habitat.simulator.scene_dataset=" + str(config_path),
        "habitat.simulator.habitat_sim_v0.gpu_device_id=" + os.environ.get("VIS_GPU", "0")])
    h = cfg.habitat
    assert h.task.measurements.success.success_distance == .1
    assert h.environment.max_episode_steps == 500 and h.task.measurements.distance_to_goal.distance_to == "VIEW_POINTS"
    rgb = h.simulator.agents.main_agent.sim_sensors.rgb_sensor
    hfov = np.deg2rad(rgb.hfov)
    camera = rgb.position[1], hfov, 2 * np.arctan(np.tan(hfov/2) * rgb.height/rgb.width)
    with read_write(cfg):
        h.simulator.agents.main_agent.sim_sensors = {}
    rays = SceneRays(source / "assembled/scenes" / (scene + ".glb"),
                     source / "habitat/scenes" / (scene + ".scene_instance.json"), maps / (scene + ".json"))
    with habitat.Env(config=cfg, dataset=ds) as env:
        surface = None
        for ep in ds.episodes:
            key = scene + "/" + ep.episode_id
            old = json.loads((E / "visibility-endpoint-v1/runs/val" / (key + ".json")).read_bytes())["both"]
            env.current_episode = ep
            env.seed(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % (2**31 - 1))
            env.reset()
            pos = np.asarray(env.sim.get_agent_state().position)
            assert np.linalg.norm(pos-ep.start_position) < .01 and env.sim.pathfinder.is_loaded
            initial = finite(env.get_metrics()["distance_to_goal"])
            assert old["category"] == ep.object_category
            assert (initial == old["initial"] or abs(initial-old["initial"]) < 1e-4)
            if surface is None:
                surface = Surface(env.sim.pathfinder, maps, scene, rays, camera, h.simulator.forward_step_size,
                                  np.deg2rad(h.simulator.turn_angle), OUT / "cache")
            policy = Navigator(env.sim, surface, ep.object_category)
            actions, positions = [], [pos.tolist()]
            while not env.episode_over:
                action = policy.act().lower()
                env.step(action)
                actions.append(action)
                positions.append(env.sim.get_agent_state().position.tolist())
            length = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
            metrics = env.get_metrics()
            success, spl, final = int(metrics["success"]), finite(metrics["spl"]), finite(metrics["distance_to_goal"])
            assert success == int(actions[-1] == "stop" and final is not None and final < .1)
            assert (old["spl"] is None) == (spl is None)
            if initial is not None and initial > 0:
                assert math.isclose(spl, success*initial/max(initial,length), abs_tol=1e-4)
            row = dict(key=key, category=ep.object_category, initial=initial, final=final, success=success,
                       spl=spl, old_success=old["success"], old_spl=old["spl"], length_m=length,
                       actions=actions, positions=positions, plans=policy.trace, stop=policy.stop_reason)
            dest = output / (ep.episode_id + ".json")
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False))
            tmp.replace(dest)
            print(key, success, spl, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

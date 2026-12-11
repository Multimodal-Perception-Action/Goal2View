"""Check real RGB input and shared native starts separately from model performance."""
import csv
import hashlib
import json
import numpy as np
from stop_eval import D, E, habitat_config, load_input, habitat

def main():
    keys = set((E / "frozen/smoke-ids.txt").read_text().splitlines())
    with (E / "official-run/association-ablation-v1/all-episodes.csv").open(encoding="utf-8-sig") as f:
        ref = {r["key"]: r["shared_initial_geodesic"] for r in csv.DictReader(f)}
    rows = []
    for scene in sorted({k.split("/")[0] for k in keys}):
        ds, sc, _, _ = load_input("val", scene, set())
        cfg = habitat_config(sc)
        with habitat.Env(config=cfg, dataset=ds) as env:
            for ep in ds.episodes:
                key = scene + "/" + ep.episode_id
                if key not in keys:
                    continue
                env.current_episode = ep
                env.seed(int(hashlib.sha256(key.encode()).hexdigest()[:8],16) % (2**31 - 1))
                obs = env.reset()
                rgb = obs["rgb"][:, :, :3]
                assert rgb.shape == (360, 640, 3) and rgb.dtype == np.uint8 and rgb.max() > rgb.min()
                pose = env.sim.get_agent_state().position
                assert np.linalg.norm(pose-ep.start_position) < .01
                distance = float(env.get_metrics()["distance_to_goal"])
                assert (not ref[key] and not np.isfinite(distance)) or abs(float(ref[key]) - distance) < 1e-4
                rows.append(dict(key=key, category=ep.object_category, camera=rgb.shape,
                                 initial=distance if np.isfinite(distance) else None,
                                 first_frame_sha256=hashlib.sha256(rgb.tobytes()).hexdigest()))
    assert {r["key"] for r in rows} == keys and len(rows) == 12
    (D / "stop-inputs.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    print("INPUTS PASS", len(rows), "RGB + native start and score; no model actions scored")

if __name__ == "__main__":
    main()


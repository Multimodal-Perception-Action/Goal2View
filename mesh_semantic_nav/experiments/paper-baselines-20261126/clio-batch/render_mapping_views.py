"""Collect registered RGB-D and oracle instance masks. No category catalogue or episodes."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dovsg-prep"))
from render_pairs import HEIGHT, K, WIDTH, Mesh


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("glbs", type=Path)
    p.add_argument("views", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("scenes", nargs="+")
    a = p.parse_args()
    for scene in a.scenes:
        root = a.out / scene
        root.mkdir(exist_ok=False, parents=True)
        view_file = a.views / (scene + ".json")
        origins = json.loads(view_file.read_bytes())["positions"]
        resource = a.glbs / (scene + ".glb")
        mesh = Mesh(resource, {})
        manifest = {"scene": scene, "known_instance_masks": True, "world_frame": "Habitat Y-up",
                    "width": WIDTH, "height": HEIGHT, "camera_height_m": 1.1, "frames": [],
                    "view_manifest_sha256": hashlib.sha256(view_file.read_bytes()).hexdigest()}
        for n, origin in enumerate(origins):
            position = np.asarray(origin) + [0, 1.1, 0]
            rc = mesh.raycaster(position)
            for turn in range(4):
                yaw = turn * np.pi / 2
                forward = np.array([np.sin(yaw), 0., -np.cos(yaw)])
                down = np.array([0., -1., 0.])
                pose = np.eye(4)
                pose[:3, :3] = np.column_stack([np.cross(down, forward), down, forward])
                pose[:3, 3] = position
                rgb, depth, ids = mesh.render(rc, pose, True)
                path = root / f"v{n}-{turn}.npz"
                np.savez_compressed(path, rgb=rgb, depth=depth, instance=ids, camera_to_world=pose, K=K)
                manifest["frames"].append({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                           "depth_pixels": int((depth > 0).sum())})
            del rc
            mesh.images.clear()
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(scene, len(manifest["frames"]), "registered RGB-D and instance frames", flush=True)


if __name__ == "__main__":
    main()

"""Expose only one hash-verified native scene to Habitat's wildcard template loader."""
import json
import os
from pathlib import Path


def scoped_assets(scene):
    exp = Path(os.environ["E"])
    data = exp / "full-data-v1"
    marker = json.loads((data / "ready" / (scene + ".json")).read_bytes())
    if not marker.get("all_hashes_verified") or marker["scene"] != scene:
        raise ValueError("Unverified scene " + scene)
    manifest = json.loads((data / "assets-manifest.json").read_bytes())
    owners = set(manifest["scene_templates"][scene])
    names = {r["path"] for r in manifest["files"]
             if Path(r["path"]).name.partition(".")[0] in owners}
    extra = data / "supplemental-objects.json"
    if extra.is_file():
        names.update(r["path"] for r in json.loads(extra.read_bytes()) if r["owner"] in owners)
    if len(names) != marker["objects_files"]:
        raise ValueError(f"Mismatch in audited object list {scene}: {len(names)}, {marker['objects_files']}")
    names.update(marker["other_files"])
    source = data / "scene_datasets/hssd-hab"
    target = Path(os.environ["W"]) / "scene-scoped-v1" / scene
    for name in sorted(names):
        link = target / name
        original = source / name
        if not original.is_file():
            raise FileNotFoundError(original)
        link.parent.mkdir(parents=True,exist_ok=True)
        try:
            link.symlink_to(original)
        except FileExistsError:
            if not link.is_symlink() or link.readlink() != original:
                raise ValueError("Stale scene overlay: " + str(link))
    return target

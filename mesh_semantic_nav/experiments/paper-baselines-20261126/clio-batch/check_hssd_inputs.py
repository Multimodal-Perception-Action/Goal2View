"""Inspect target-independent HSSD inputs for Clio without opening the scoring file."""
import argparse
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path


def glb_inventory(path):
    with path.open("rb") as source:
        magic, version, size, chunk_size, kind = struct.unpack("<4sIII4s", source.read(20))
        if (magic, version, size, kind) != (b"glTF", 2, path.stat().st_size, b"JSON"):
            raise ValueError(f"Invalid GLB header: {path}")
        model = json.loads(source.read(chunk_size))
    return {"bytes": size, "meshes": len(model["meshes"]), "materials": len(model.get("materials", [])),
            "textures": len(model.get("textures", [])), "asset_nodes": sum(
                "fp_asset" in node.get("extras", {}) for node in model["nodes"])}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("release", type=Path, help="HSSD directory containing assembled/ and habitat/")
    parser.add_argument("output", type=Path)
    parser.add_argument("--frozen", default=Path(__file__).resolve().parent.parent / "frozen", type=Path)
    args = parser.parse_args()
    frozen = json.loads((args.frozen / "freeze.json").read_bytes())
    for name in ["smoke-ids.txt", "policy-inputs.jsonl"]:
        if hashlib.sha256((args.frozen / name).read_bytes()).hexdigest() != frozen["files_sha256"][name]:
            raise ValueError(f"Frozen task input was modified: {name}")
    selected = set((args.frozen / "smoke-ids.txt").read_text().splitlines())
    rows = [json.loads(line) for line in (args.frozen / "policy-inputs.jsonl").read_text().splitlines()]
    rows = [row for row in rows if row["key"] in selected]
    if len(rows) != frozen["smoke_count"] or {row["key"] for row in rows} != selected:
        raise ValueError("Frozen episode list mismatch")
    result = {"task_categories": frozen["categories"], "scenes": {}}
    for scene in frozen["smoke_scenes"]:
        inputs = [row for row in rows if row["scene"] == scene]
        inventory = glb_inventory(args.release / "assembled" / "scenes" / (scene + ".glb"))
        source = args.release / "habitat" / "scenes" / (scene + ".scene_instance.json")
        placements = json.loads(source.read_bytes())["object_instances"]
        result["scenes"][scene] = {"frozen_policy_inputs": len(inputs),
                                   "categories": dict(Counter(row["category"] for row in inputs)),
                                   "object_placements": len(placements), "glb": inventory}
    result["required_upstream_input"] = (
        "Feature-bearing 3D segment graph from target-independent mapping views, or the same "
        "published prior for all map methods. Mesh geometry alone has no Clio visual features.")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

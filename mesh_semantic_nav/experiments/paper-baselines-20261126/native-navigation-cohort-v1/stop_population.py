"""Frozen episode populations, no annotation or GT is forwarded to the policy process."""
from pathlib import Path
import csv
import gzip
import hashlib
import json

ROOT = Path(__file__).resolve().parent
E = ROOT.parent
M = E / "mp3d-objectnav-transfer-v1"

def keys(dataset, phase):
    if dataset == "hssd":
        if phase == "pilot":
            selected = (E / "frozen/smoke-ids.txt").read_text().splitlines()
        else:
            with (E / "external-four-v1/results/paired-1248.csv").open(encoding="utf-8-sig") as stream:
                selected = [row["key"] for row in csv.DictReader(stream)]
    else:
        freeze = json.loads((M / "frozen/freeze.json").read_text())
        selected = [f"{scene}/{i}" for scene, ids in freeze[phase].items() for i in ids]
    expected = 12 if phase == "pilot" else {"hssd": 1248, "mp3d": 2195}[dataset]
    assert len(selected) == len(set(selected)) == expected
    return selected

def scene_input(dataset, scene):
    if dataset == "hssd":
        from evaluate import load_input
        ds, config, _, _ = load_input("val", scene, set())
        return ds, config
    from habitat.datasets.object_nav.object_nav_dataset import ObjectNavDatasetV1
    mesh = json.loads((M / "frozen/freeze.json").read_text())["meshes"][scene]
    ds = ObjectNavDatasetV1()
    with gzip.open(M / "data/val/content" / f"{scene}.json.gz", "rt") as f:
        ds.from_json(f.read())
    for ep in ds.episodes:
        ep.scene_id = mesh
    return ds, None

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

if __name__ == "__main__":
    root = ROOT / "stopwatch"
    root.mkdir(exist_ok=True)
    out = {}
    for ds in ["hssd","mp3d"]:
        pilot, full = (keys(ds,p) for p in ["pilot","full"])
        assert set(pilot) <= set(full)
        out[ds] = {"pilot":pilot,"full":full,"sha256":hashlib.sha256("\n".join(full).encode()).hexdigest()}
    path = root / "population.json"
    encoded = json.dumps(out,sort_keys=True).encode()
    if path.is_file() and path.read_bytes() != encoded:
        raise RuntimeError("Population changed")
    path.write_bytes(encoded)
    print({d:(len(v["pilot"]),len(v["full"]),v["sha256"]) for d,v in out.items()})


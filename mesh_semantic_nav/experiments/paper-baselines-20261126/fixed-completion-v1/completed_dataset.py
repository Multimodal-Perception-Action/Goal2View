"""Read one completed dataset while the other finishes; never executes actions."""
import gzip
import json
import math
from pathlib import Path
from statistics import mean
import sys

root = Path(__file__).resolve().parent
dataset = sys.argv[1]
manifest = json.loads((root.parent / "known-mesh-external-v1" / f"freeze-{dataset}.json").read_bytes())["full"]
groups = {}
for scene, ids in manifest.items():
    for episode in ids:
        key = scene + "/" + episode
        path = root / "episodes" / dataset / (key + ".json.gz")
        with gzip.open(path, "rt") as source:
            item = json.load(source)
        assert item["key"] == key
        for group, idx in item["selected"].items():
            pool = item["pools"][group.split("/")[0]]
            trace = item["traces"][item["trace_id"][group]]
            assert trace["goal"] == (pool["points"][idx] if idx is not None else None)
            success = trace["success"]
            assert success == int(trace["actions"][-1] == 0 and trace["final"] is not None and trace["final"] < .1)
            spl = trace["spl"] if item["initial"] and item["initial"] > 0 else None
            groups.setdefault(group, {})[key] = dict(a=int(bool(pool["eligible"])), s=int(idx in pool["eligible"]),
                                                       h=success, spl=spl, length=trace["length_m"])
expected = {"hssd": (1248, 1217), "mp3d": (2195, 2195)}[dataset]
summary = {}
for g, data in groups.items():
    rows = list(data.values())
    spl = [r["spl"] for r in rows if r["spl"] is not None]
    assert (len(rows), len(spl)) == expected
    summary[g] = [sum(r[k] for r in rows) for k in ("a", "s", "h")] + [mean(spl)]
pairs = {}
for method in ("mapg", "visibility"):
    a, b = groups["geometry/" + method], groups["dual/" + method]
    assert a.keys() == b.keys()
    both = [k for k in a if a[k]["h"] and b[k]["h"]]
    pairs[method] = dict(gain=sum(b[k]["h"] > a[k]["h"] for k in a), loss=sum(b[k]["h"] < a[k]["h"] for k in a),
                         both=len(both), path_a=mean(a[k]["length"] for k in both), path_b=mean(b[k]["length"] for k in both))
output = dict(dataset=dataset, counts=expected, summary=summary, geometry_to_dual=pairs)
(root / (dataset + "-preliminary.json")).write_text(json.dumps(output, indent=2))
print(output, flush=True)

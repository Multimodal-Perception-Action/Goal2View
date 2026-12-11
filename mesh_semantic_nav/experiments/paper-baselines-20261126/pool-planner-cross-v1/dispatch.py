import argparse
import collections
import concurrent.futures
import csv
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from common import DATASETS, E, OLD, POOLS, ROOT, SCORES, atomic, manifest, result, save, sha, validate_run

GROUPS = [p + "/" + m for p in POOLS for m in SCORES]


def prepare(lane):
    source = OLD / "readout/by-episode.csv"
    with source.open(encoding="utf-8-sig") as f:
        entries = list(csv.DictReader(f))
    hashes = {}
    for ds in DATASETS:
        ids = {r["key"]: int(r["instance"]) if r["instance"] else None for r in entries if r["dataset"] == ds}
        assert set(ids) == {scene + "/" + i for scene, group in manifest(ds)["full"].items() for i in group}
        assert len(ids) == {"hssd": 1248, "mp3d": 2195}[ds]
        assert sum(map(len, manifest(ds)["pilot"].values())) == 12
        encoded = json.dumps(ids, sort_keys=True).encode()
        path = ROOT / "frozen" / (ds + "-instances.json")
        if path.exists():
            assert encoded == path.read_bytes()
        else:
            atomic(path, encoded)
        hashes[ds] = {"ids": sha(encoded), "manifest": sha((OLD / ("freeze-" + ds + ".json")).read_bytes())}
        old_cache = E / ("hssd-surface-transfer-v1" if ds == "hssd" else "mp3d-multifloor-v1") / "cache"
        for src in old_cache.glob("*/*.npz"):
            dest = ROOT / ("cache-" + lane) / ds / src.parent.name / src.name
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
    hashes["code"] = {p.name:sha(p.read_bytes()) for p in ROOT.glob("*.py")}
    save(ROOT / lane / "frozen.json", hashes)


def task(job):
    lane, ds, scene, phase = job
    script = "pool_run.py" if lane == "pools" else "route_run.py"
    logs = ROOT / lane / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / (phase + "-" + ds + "-" + scene + ".log")).open("a") as log:
        subprocess.run(["bash", str(E / "mp3d-objectnav-transfer-v1/stage.sh"), str(ROOT / script), ds, scene, phase],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def report(lane, ds, phase):
    rows = []
    for s, ids in manifest(ds)[phase].items():
        for i in ids:
            key = s + "/" + i
            with gzip.open(result(lane, ds, key), "rt") as f:
                row = json.load(f)
            assert row["key"] == key
            if lane == "pools":
                assert set(row["pools"]) == set(POOLS)
                k = min(100, *row["raw_size"].values())
                for name in POOLS:
                    g = row["pools"][name]
                    assert len(g["points"]) == k and set(g["methods"]) == set(SCORES)
                    for method, r in g["methods"].items():
                        idx = r["index"]
                        assert r["endpoint"] == (None if idx is None else g["points"][idx])
                        assert r["selected_official"] == (idx in g["official_indices"])
                        validate_run(r, row["initial"])
                        rows.append(dict(key=key, group=name + "/" + method, instance=row["instance"], candidates=k,
                            raw=row["raw_size"][name], available=int(bool(g["official_indices"])),
                            selected=int(r["selected_official"]), hit=r["success"], length=r["length_m"],
                            spl=r["spl"] if row["initial"] and row["initial"] > 0 else None,
                            steps=len(r["actions"]), last_stop=int(r["actions"][-1] == 0), digest=g["digest"]))
            else:
                assert set(row["methods"]) == {"hov", "detour"}
                for method, r in row["methods"].items():
                    validate_run(r, row["initial"])
                    assert r["candidate_digest"] == row["candidate_digest"]
                    rows.append(dict(key=key, group=method, candidates=row["count"], digest=row["candidate_digest"],
                            hit=r["success"], length=r["length_m"], steps=len(r["actions"]), last_stop=int(r["actions"][-1] == 0),
                            spl=r["spl"] if row["initial"] and row["initial"] > 0 else None))
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    summary = {}
    for name, rr in groups.items():
        n = len(rr)
        assert n == len({r["key"] for r in rr}) == sum(map(len, manifest(ds)[phase].values()))
        valid = [r["spl"] for r in rr if r["spl"] is not None]
        summary[name] = dict(n=n, hits=sum(r["hit"] for r in rr), sr=sum(r["hit"] for r in rr)/n,
                             spl_n=len(valid), spl=sum(valid)/len(valid) if valid else None,
                             nonempty=sum(r["candidates"]>0 for r in rr))
        if lane == "pools":
            summary[name].update(pool_has_official=sum(r["available"] for r in rr),
                                 selected_official=sum(r["selected"] for r in rr))
        if phase=="pilot":
            assert any(r["length"] > .01 for r in rr), ("no movement", ds, name)
    if phase=="pilot" and lane=="route":
        # The small sample must actually exercise the HOV skeleton.
        assert any(json.loads(gzip.decompress(result(lane,ds,r["key"]).read_bytes()))
                   ["methods"]["hov"]["skeleton_plans"] for r in groups["hov"])
    out = ROOT / lane / "readout"
    out.mkdir(parents=True,exist_ok=True)
    tmp = out / (ds + "-" + phase + ".tmp")
    with tmp.open("w",newline="") as f:
        writer=csv.DictWriter(f,rows[0].keys());writer.writeheader();writer.writerows(rows)
    tmp.replace(out / (ds + "-" + phase + ".csv"))
    save(out / (ds + "-" + phase + ".json"), summary)
    print(ds,phase,summary,flush=True)


def main(lane, workers):
    folder = ROOT / lane
    folder.mkdir(exist_ok=True)
    lock=(folder / "run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    prepare(lane)
    for phase in ("pilot","full"):
        jobs_by_ds=[[ (lane, ds, scene, phase) for scene in manifest(ds)[phase]] for ds in DATASETS]
        import itertools
        jobs=[j for pair in itertools.zip_longest(*jobs_by_ds) for j in pair if j]
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            list(pool.map(task,jobs))
        for ds in DATASETS:
            report(lane,ds,phase)
        save(folder / (phase + "-passed.json"), {"datasets":list(DATASETS),"validated":True})
    print("COMPLETE",flush=True)


if __name__=="__main__":
    main(sys.argv[1], int(sys.argv[2]))


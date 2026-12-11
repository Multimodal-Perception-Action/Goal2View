import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
E = ROOT.parent
OLD = E / "known-mesh-external-v1"
sys.path.insert(0, str(OLD))
DATASETS = ("hssd", "mp3d")
POOLS = ("wide", "geometry", "dual")
SCORES = ("mapg", "visibility")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def save(path, row):
    atomic(path, json.dumps(row, allow_nan=False, separators=(",", ":")).encode())


def manifest(ds):
    return json.loads((OLD / ("freeze-" + ds + ".json")).read_bytes())


def result(lane, ds, key):
    return ROOT / lane / "episodes" / ds / (key + ".json.gz")


def seed(key):
    return int(sha(key.encode())[:8], 16) % (2**31-1)


def validate_run(r, initial):
    a, pos = r["actions"], r["positions"]
    assert 1 <= len(a) <= 500 and len(pos) == len(a) + 1
    assert r["success"] == int(a[-1] == 0 and r["final"] is not None and r["final"] < .1)
    if initial is not None and initial > 0:
        assert math.isclose(r["spl"], r["success"] * initial / max(initial, r["length_m"]), abs_tol=1e-4)


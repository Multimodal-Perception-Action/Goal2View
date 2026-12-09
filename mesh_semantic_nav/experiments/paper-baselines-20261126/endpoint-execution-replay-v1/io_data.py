import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
E = ROOT.parent
PREVIOUS = E / "pool-planner-cross-v1"
sys.path.insert(0, str(PREVIOUS))
from common import atomic, manifest, result, save, seed, validate_run


def read_record(ds, key):
    return json.loads(gzip.decompress(result("pools", ds, key).read_bytes()))


def old_rows(ds):
    with (PREVIOUS/"pools-exact"/"readout"/(ds+"-full.csv")).open() as f:
        return {(r["key"], r["group"].split("/")[1]):r for r in csv.DictReader(f) if r["group"].startswith("dual/")}


def targets():
    rows=old_rows("hssd")
    keys=sorted(k for (k,m),r in rows.items() if m=="visibility" and r["selected"]=="1" and r["hit"]=="0")
    assert len(keys)==125
    return keys


def dump_csv(path, rows):
    import io
    stream=io.StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path,stream.getvalue().encode())


def record_path(mode,ds,key):
    return ROOT/mode/ds/(key+".json.gz")


def store_record(path, obj):
    atomic(path,gzip.compress(json.dumps(obj,allow_nan=False).encode(),compresslevel=2))


def stored(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def challenge():
    return sorted(targets(), key=lambda k:hashlib.sha256(k.encode()).hexdigest())[:8]


def experiment_ids(ds, phase):
    groups=manifest(ds)[phase]
    if ds=="hssd" and phase=="pilot":
        for key in challenge():
            s,i=key.split("/")
            ids=groups.setdefault(s,[])
            if i not in ids:ids.append(i)
    return groups


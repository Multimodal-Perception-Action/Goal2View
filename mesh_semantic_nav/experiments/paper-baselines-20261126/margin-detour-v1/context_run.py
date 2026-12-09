"""Use frozen experiment inputs and keep all outputs in this run directory."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "conditional-stance-v1"
sys.path.insert(0, str(PREV))
from paths_case import ALWAYS, BASE, REPAIR, E, jobs, read_record, save, stored, store_record, validate_run, dump_csv

def csvrows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def path(ds, key):
    return ROOT / "runs" / ds / (key + ".json.gz")

def historical(ds, key):
    return stored(PREV / "episodes" / ds / (key + ".json.gz"))

def by_scene(keys):
    result = {}
    for key in keys:
        scene, ep = key.split("/")
        result.setdefault(scene, []).append(ep)
    return result

def phase_jobs(ds, phase):
    if phase == "full":
        return jobs(ds, phase)
    if ds == "hssd":
        return by_scene([r["key"] for r in csvrows(ROOT / "hssd-replay.csv") if r["version"] == "cond"])
    return jobs(ds, "pilot")


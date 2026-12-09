import csv
import gzip
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
E=ROOT.parent
REPAIR=E/"endpoint-execution-replay-v1"
BASE=E/"pool-planner-cross-v1"
sys.path.insert(0,str(REPAIR))
from io_data import atomic, dump_csv, manifest, read_record, save, stored, store_record, validate_run


def cohort():
    with (REPAIR/"full-paired.csv").open() as f:
        rows={(r["key"],r["method"]):r for r in csv.DictReader(f) if r["dataset"]=="mp3d"}
    out={"diagnose":[],"mapg_only":[],"ours_only":[]}
    for key,m in rows:
        if m!="visibility":continue
        a,b=rows[key,m],rows[key,"mapg"]
        if a["hit"]=="0" and b["hit"]=="1":
            out["mapg_only"].append(key)
            if a["selected"]=="0" and b["selected"]=="1":out["diagnose"].append(key)
        if a["hit"]=="1" and b["hit"]=="0":out["ours_only"].append(key)
    assert [len(v) for v in out.values()]==[43,52,17]
    return out


def jobs(ds,phase):
    if phase=="full":return manifest(ds)["full"]
    if phase=="pilot" and ds=="hssd":return manifest(ds)["pilot"]
    co=cohort()
    keys=co["diagnose"] if phase=="diagnose" else co["mapg_only"]+co["ours_only"]
    result={}
    for k in keys:
        s,i=k.split("/")
        result.setdefault(s,[]).append(i)
    return result


def record(ds,key):
    return ROOT/"episodes"/ds/(key+".json.gz")


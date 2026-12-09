import collections
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean

BASE=Path(__file__).resolve().parent
phase=sys.argv[1]
tasks=json.loads((BASE/"manifest.json").read_bytes())["tasks"]
keys={s+"/"+i for s,ids in tasks.items() for i,g in ids.items() if phase=="full" or g!="remaining"}
diag={r["key"]:r for p in (BASE/"diagnostics").glob("*/*.json") for r in [json.loads(p.read_bytes())]}
assert len(diag)==507 and all(r["first_action"]=="STOP" and r["stop"]=="no_same_floor_plan" for r in diag.values())
records=[json.loads((BASE/"runs"/(k+".json")).read_bytes()) for k in sorted(keys)]
assert len(records)==(2195 if phase=="full" else 507)
for r in records:
    assert len(r["positions"])==len(r["actions"])+1==r["steps"]+1<=501
    assert r["success"]==int(r["actions"][-1]=="stop" and r["final"] is not None and r["final"]<.1)
    assert not r["success"] or r["stop"] is not None or r["actions"][-1]=="stop"
def metrics(rr):
    return dict(n=len(rr),baseline=sum(r["old_success"] for r in rr),hits=sum(r["success"] for r in rr),
       sr=mean(r["success"] for r in rr),spl=mean(r["spl"] for r in rr),old_spl=mean(r["old_spl"] for r in rr),
       gained=sum(r["success"]>r["old_success"] for r in rr),lost=sum(r["success"]<r["old_success"] for r in rr))
report={"all":metrics(records),"groups":{},"diagnosis":{},"scenes":{}}
for group in ("height","other","remaining"):
    subset=[r for r in records if r["group"]==group]
    if subset:report["groups"][group]=metrics(subset)
for s in tasks:
    subset=[r for r in records if r["key"].split("/")[0]==s]
    if subset:report["scenes"][s]=metrics(subset)
for cause in {r["cause"] for r in diag.values()}:
    report["diagnosis"][cause]=metrics([r for r in records if r["key"] in diag and diag[r["key"]]["cause"]==cause])
fields=["key","group","category","old_success","success","old_spl","spl","steps","stop","length_m","initial","final","cause"]
with (BASE/(phase+"-episodes.csv")).open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");writer.writeheader()
    for r in records: writer.writerow(dict(r,cause=diag.get(r["key"],{}).get("cause","")))
(BASE/(phase+"-summary.json")).write_text(json.dumps(report,indent=2))
print(json.dumps(report["all"]),flush=True)

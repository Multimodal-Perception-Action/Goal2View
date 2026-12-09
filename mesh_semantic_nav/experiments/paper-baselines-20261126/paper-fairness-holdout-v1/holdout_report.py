"""Paired original-score readout over the three prospectively fixed buildings."""
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
ROOT=Path(__file__).resolve().parent
with (ROOT/"paired.csv").open(newline="") as f:rows=list(csv.DictReader(f))
expected=json.loads((ROOT/"holdout-frozen.json").read_bytes())["tasks"]
assert {(r["scene"],r["task"]) for r in rows}=={(s,k) for s in expected for k in expected[s]}
def summarize(items):
    x={}
    shared=[r for r in items if r["B_hit"]==r["D_hit"]=="1"]
    for method in "BD":
        p=method+"_"
        spl=[float(r[p+"spl"]) for r in items if r[p+"spl"]]
        x[method]=dict(n=len(items),success=sum(int(r[p+"hit"]) for r in items),spl_n=len(spl),spl=mean(spl) if spl else None,
                       has_good=sum(int(r[p+"has_good"]) for r in items),selected=sum(int(r[p+"selected"]) for r in items),
                       candidates_mean=mean(int(r[p+"candidates"]) for r in items),
                       shared_path_m=mean(float(r[p+"path"]) for r in shared) if shared else None)
    x["only_B"]=sum(r["B_hit"]=="1" and r["D_hit"]=="0" for r in items)
    x["only_D"]=sum(r["D_hit"]=="1" and r["B_hit"]=="0" for r in items)
    x["common"]=len(shared)
    return x
out={"buildings":{s:summarize([r for r in rows if r["scene"]==s]) for s in expected},"all":summarize(rows)}
(ROOT/"holdout-results.json").write_text(json.dumps(out,indent=2))
for s,v in [*out["buildings"].items(),("all",out["all"])]:print(s,v["B"]["success"],v["D"]["success"],v["only_B"],v["only_D"],v["B"]["spl"],v["D"]["spl"])


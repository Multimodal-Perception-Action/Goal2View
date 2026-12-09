"""Independent check for a dataset once all its trajectories have been written."""
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paths_run import *

def audit(ds):
    with (REPAIR/"full-paired.csv").open() as f:
        old={(r["key"],r["method"]):r for r in csv.DictReader(f) if r["dataset"]==ds}
    paths=[(s+"/"+i,record(ds,s+"/"+i)) for s,g in manifest(ds)["full"].items() for i in g]
    missing=sum(not p.exists() for k,p in paths)
    if missing:
        print(ds,"pending",missing)
        return
    sums=dict(hits=0,n=len(paths),spl_total=0.,spl_n=0,common3=0,common_new_m_total=0.,gain=0,loss=0)
    for key,p in paths:
        obj=stored(p)
        a,b=old[key,"visibility"],old[key,"mapg"]
        n=obj["run"]
        validate_run(n,obj["initial"])
        h=n["success"]
        sums["hits"]+=h
        sums["gain"]+=h>int(a["hit"]);sums["loss"]+=h<int(a["hit"])
        if a["spl"]:
            sums["spl_n"]+=1;sums["spl_total"]+=n["spl"]
        if h and a["hit"]=="1" and b["hit"]=="1":
            sums["common3"]+=1;sums["common_new_m_total"]+=n["length_m"]
    sums["spl"]=sums["spl_total"]/sums["spl_n"]
    sums["new_common_m"]=sums["common_new_m_total"]/sums["common3"]
    save(ROOT/"audit"/(ds+"-independent.json"),sums)
    print(ds,sums)

if __name__=="__main__":audit(sys.argv[1])


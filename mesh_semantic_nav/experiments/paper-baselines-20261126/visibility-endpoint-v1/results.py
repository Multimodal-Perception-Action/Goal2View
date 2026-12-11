"""Paired metrics, provenance and original-score checks for the four frozen conditions."""
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
E=OUT.parent
MODES=["original","select","stop","both"]

def read_keys(file):
    with file.open(encoding="utf-8-sig") as f:return [r["key"] for r in csv.DictReader(f)]

def write_csv(path,items):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=items[0].keys());w.writeheader();w.writerows(items)

def score(label,keys):
    directory=OUT/"runs"/("blind" if label=="blind" else "val")
    summaries=[]; episodes=[]; by_scene=defaultdict(list)
    for k in keys:
        data=json.loads((directory/(k+".json")).read_bytes())
        row={"key":k,"scene":k.split("/")[0],"category":data["original"]["category"],"initial_distance":data["original"]["initial"]}
        assert len({data[m]["seed"] for m in MODES})==len({data[m]["initial"] for m in MODES})==1
        for mode in MODES:
            r=data[mode]
            assert r["key"]==k and r["success"]==int(r["actions"][-1]=="stop" and r["final"] is not None and r["final"]<.1)
            raw=sum(math.dist(a,b) for a,b in zip(r["positions"],r["positions"][1:]))
            assert abs(raw-r["length_m"])<.002
            if r["initial"] is not None and r["initial"]>0:
                assert abs(r["success"]*r["initial"]/max(raw,r["initial"])-r["spl"])<1e-4
            assert (r["spl"] is None)==(data["original"]["spl"] is None)
            if mode=="original" and label!="blind":assert r["verified_archive"]
            for field in ["success","spl","length_m","steps","stop","veto","terminal_turns","actual_visibility_stops","fallbacks","final"]:
                row[mode+"_"+field]=r[field]
            row[mode+"_endpoint"]=str(r["trace"][0]["endpoint_rc"]) if r["trace"] else ""
        episodes.append(row);by_scene[row["scene"]].append(row)
    def get(items,mode):
        success=sum(r[mode+"_success"] for r in items)
        vals=[r[mode+"_spl"] for r in items if r[mode+"_spl"] is not None]
        common=[r for r in items if r[mode+"_success"] and r["original_success"]]
        return dict(method=mode,n=len(items),hits=success,sr=success/len(items),n_spl=len(vals),
            spl=statistics.mean(vals) if vals else None,spl_sum=sum(vals),
            recovered=sum(r[mode+"_success"] and not r["original_success"] for r in items),
            lost=sum(not r[mode+"_success"] and r["original_success"] for r in items),
            common_success=len(common),common_mean_length_diff_m=statistics.mean(r[mode+"_length_m"]-r["original_length_m"] for r in common) if common else None,
            confirmed_stops=sum(bool(r[mode+"_actual_visibility_stops"]) for r in items),
            vetoed=sum(bool(r[mode+"_veto"]) for r in items),turned=sum(bool(r[mode+"_terminal_turns"]) for r in items),
            fallback=sum(bool(r[mode+"_fallbacks"]) for r in items),
            successful_unconfirmed_stops=sum(bool(r[mode+"_success"] and not r[mode+"_actual_visibility_stops"]) for r in items) if mode in ("stop","both") else None)
    scenes=[]
    for k,items in sorted(by_scene.items()):
        for m in MODES:scenes.append(dict(scene=k,**get(items,m)))
    for m in MODES:
        x=get(episodes,m); groups=[s for s in scenes if s["method"]==m];base=[s for s in scenes if s["method"]=="original"]
        if len(groups)>2:
            idx=np.random.default_rng(20261126).integers(0,len(groups),size=(20000,len(groups)))
            def sums(v):return np.array(v)[idx].sum(1)
            sr=sums([a["hits"]-b["hits"] for a,b in zip(groups,base)])/sums([a["n"] for a in groups])
            sp=sums([a["spl_sum"]-b["spl_sum"] for a,b in zip(groups,base)])/sums([a["n_spl"] for a in groups])
            x.update(sr_delta_ci=np.quantile(sr,[.025,.975]).tolist(),spl_delta_ci=np.quantile(sp,[.025,.975]).tolist())
        summaries.append(x)
    dest=OUT/"results";dest.mkdir(exist_ok=True)
    write_csv(dest/(label+"-episodes.csv"),episodes)
    write_csv(dest/(label+"-scenes.csv"),scenes)
    (dest/(label+"-summary.json")).write_text(json.dumps(summaries,indent=2))
    print(label,[(r["method"],r["hits"],round(r["spl"],5) if r["spl"] is not None else None,r["recovered"],r["lost"]) for r in summaries],flush=True)

def main(label):
    pilot=read_keys(E/"hov-dual-replay-v1/discordant_71.csv")
    val=read_keys(E/"external-four-v1/results/paired-1248.csv")
    if label=="blind":
        s=json.loads((OUT/"blind/tasks.json").read_bytes());keys=[k+"/"+e for k,x in s.items() for e in x]
    elif label=="pilot":keys=pilot
    elif label=="val":keys=val
    elif label=="other1177":keys=[k for k in val if k not in set(pilot)]
    else:raise ValueError(label)
    score(label,keys)
if __name__=="__main__":main(sys.argv[1])

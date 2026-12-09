"""Compare native scores on the same keys and emit an auditable paired table."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from common import HERE,ROOT
from score import score

M=("vlmaps","conceptgraphs","ovsg","hovsg")
BASE=("official","dual","clio","association_off")
def main():
    root=HERE/"results"
    base=ROOT/"official-run/association-ablation-v1/all-episodes.csv"
    with base.open() as h:data={r["key"]:r for r in csv.DictReader(h)}
    assert len(data)==1248
    all_scores={};paired={}
    for m in M:
        pilot=json.loads((root/f"{m}-pilot.json").read_text())
        assert pilot["n"]==12
        if not pilot["functional_pass"]:continue
        stat=score(m,"full")
        with (root/f"{m}-full.csv").open() as h: rows={r["key"]:r for r in csv.DictReader(h)}
        assert set(rows)==set(data)
        all_scores[m]=stat
        for key,r in data.items():
            item=rows[key]
            r[m+"_SR"]=item["success"];r[m+"_SPL"]=item["spl"]
            assert item["category"]==r["category"]
        both=sum(bool(int(float(r["dual_SR"]))) and bool(int(r[m+"_SR"])) for r in data.values())
        ds=sum(float(r["dual_SR"]) for r in data.values())
        paired[m]=dict(both=both,dual_only=int(ds)-both,external_only=stat["hits"]-both,neither=len(data)-int(ds)-stat["hits"]+both)
    methods=[*BASE,*all_scores]
    common=[r for r in data.values() if all(r[m+"_SPL"]!="" for m in methods)]
    overview={m:dict(hits=int(sum(float(r[m+"_SR"]) for r in data.values())),SR=mean(float(r[m+"_SR"]) for r in data.values()),
        SPL=mean(float(r[m+"_SPL"]) for r in common)) for m in methods}
    cols=["key","category"]+[m+"_"+k for m in methods for k in ("SR","SPL")]
    with (root/"paired-1248.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore");w.writeheader();w.writerows(data.values())
    by_scene={}
    for key,row in data.items():
        by_scene.setdefault(key.split("/")[0],[]).append(row)
    with (root/"per-scene.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["scene","method","tasks","hits","SR","common_SPL_n","common_SPL"])
        for scene,rr in sorted(by_scene.items()):
            finite=[r for r in rr if all(r[m+"_SPL"]!="" for m in methods)]
            for m in methods:
                hits=int(sum(float(r[m+"_SR"]) for r in rr))
                w.writerow([scene,m,len(rr),hits,hits/len(rr),len(finite),mean(float(r[m+"_SPL"]) for r in finite) if finite else None])
    concept_ovsg={}
    if "conceptgraphs" in methods and "ovsg" in methods:
        for a in (0,1):
            for b in (0,1):
                concept_ovsg[f"concept_{a}_ovsg_{b}"]=sum(int(r["conceptgraphs_SR"])==a and int(r["ovsg_SR"])==b for r in data.values())
    result=dict(n=len(data),scenes=len(by_scene),common_spl=len(common),nonfinite=len(data)-len(common),
        results=overview,paired_with_dual=paired,concept_ovsg_pairs=concept_ovsg,raw_baseline_register_sha256=hashlib.sha256(base.read_bytes()).hexdigest())
    (root/"comparison.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
if __name__=="__main__":main()

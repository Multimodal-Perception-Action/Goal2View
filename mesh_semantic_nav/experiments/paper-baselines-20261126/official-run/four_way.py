"""Audit original per-action records for the four static HSSD methods on frozen IDs."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from statistics import mean

METHODS=("official","dual","clio","association_off")


def atomic_rows(path,rows):
    temp=path.with_suffix(".tmp")
    with temp.open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def collect(root):
    scripts=root/"official-run"
    out=scripts/"association-ablation-v1"
    clio_path=root/"clio-batch/hssd-audit-v1/coverage/all-original-episodes.csv"
    with clio_path.open() as f:
        clio_index={r["key"]:r["record"] for r in csv.DictReader(f) if r["record"]}
    frozen=root/"frozen/policy-inputs.jsonl"
    filehash=hashlib.sha256(frozen.read_bytes()).hexdigest()
    assert filehash==json.loads((frozen.parent/"freeze.json").read_bytes())["files_sha256"][frozen.name]
    expected={r["key"]:r for r in map(json.loads,frozen.read_text().splitlines())}
    counts={m:0 for m in METHODS}
    values={m:[] for m in METHODS}
    categories={}
    rows=[]
    for key,q in expected.items():
        scene,ep=key.split("/")
        files={}
        for m in ("official","dual"):
            standard=scripts/"paired-v1/full"/m/scene/(ep+".json")
            audit=scripts/"input-audit"/scene/"undefined-runs"/m/(ep+".json")
            present=[p for p in [standard,audit] if p.is_file()]
            if len(present)>1:
                raise ValueError(f"Duplicate original scores: {key} {m}")
            if present: files[m]=present[0]
        new=out/"full"/scene/(ep+".json")
        if new.is_file():files["association_off"]=new
        if key in clio_index:
            path=root/"clio-batch"/clio_index[key]
            if not path.is_file():
                raise FileNotFoundError(path)
            files["clio"]=path
        record={m:json.loads(p.read_bytes()) for m,p in files.items()}
        starts=[]
        geodesics=[]
        seeds=[]
        row=dict(key=key,category=q["category"],shared_initial_geodesic=None)
        for m in METHODS:
            r=record.get(m)
            if r:
                assert r["key"]==key and r["category"]==q["category"] and r["success"] in (0.,1.)
                assert len(r["actions"])==r["steps"] and len(r["positions"])==r["steps"]+1
                start=r["positions"][0]
                assert max(abs(a-b) for a,b in zip(start,q["start_position"]))<.01
                starts.append(start);geodesics.append(r["initial_geodesic"]);seeds.append(r["seed"])
                counts[m]+=1;values[m].append(r)
            row[m+"_ran"]=r is not None
            row[m+"_SR"]=None if r is None else r["success"]
            row[m+"_SPL"]=None if r is None else r["spl"]
        if starts:
            assert all(v==starts[0] for v in starts) and len(set(seeds))==1
            assert all(v==geodesics[0] or (v is not None and geodesics[0] is not None and abs(v-geodesics[0])<1e-4) for v in geodesics)
            row["shared_initial_geodesic"]=geodesics[0]
        a,b=record.get("dual"),record.get("association_off")
        for method,folder in (("dual",root/"dual_map/full_semantic_maps_v1"),
                              ("clio",root/"clio-batch/hssd-graph-v1/semantic_maps")):
            handle=(scene,method)
            if handle not in categories:
                path=folder/(scene+".json")
                categories[handle]=(Counter(i["category"] for i in json.loads(path.read_bytes())["entities"])
                                    if path.exists() else None)
            cat=categories[handle]
            row[method+"_category_instances"]=None if cat is None else cat[q["category"]]
        row["clio_steps"]=record["clio"]["steps"] if "clio" in record else None
        row["clio_stop_reason"]=record.get("clio",{}).get("stop_reason")
        row["same_actions"]=row["same_poses"]=None
        if a and b:
            row["same_actions"]=a["actions"]==b["actions"]
            row["same_poses"]=a["positions"]==b["positions"]
        rows.append(row)
    totals={}
    for m,rr in values.items():
        valid=[r["spl"] for r in rr if r["spl"] is not None]
        totals[m]=dict(actual=len(rr),pending=len(expected)-len(rr),successes=int(sum(r["success"] for r in rr)),
                       SR=sum(r["success"] for r in rr)/len(expected) if len(rr)==len(expected) else None,
                       SPL_defined=mean(valid) if valid and len(rr)==len(expected) else None,
                       SPL_denominator=len(valid),undefined_SPL=len(rr)-len(valid))
    paired=[r for r in rows if r["same_actions"] is not None]
    comparison=dict(paired=len(paired),same_actions=sum(r["same_actions"] for r in paired),
                    same_poses=sum(r["same_poses"] for r in paired),
                    on_only=sum(r["dual_SR"]>r["association_off_SR"] for r in paired),
                    off_only=sum(r["dual_SR"]<r["association_off_SR"] for r in paired),
                    differing_SPL=sum(r["dual_SPL"]!=r["association_off_SPL"] for r in paired))
    common=[r for r in rows if all(r[m+"_ran"] and r[m+"_SPL"] is not None for m in METHODS)]
    summary=dict(expected=len(rows),scenes=len({r["scene"] for r in expected.values()}),
                 complete=all(n==len(rows) for n in counts.values()),methods=totals,association=comparison,
                 common_SPL_count=len(common))
    if summary["complete"]:
        summary["common_SPL"]={m:mean(r[m+"_SPL"] for r in common) for m in METHODS}
        for method in ("official","clio"):
            pairs=Counter((int(r["dual_SR"]),int(r[method+"_SR"])) for r in rows)
            summary["dual_vs_"+method]=dict(both=pairs[1,1],only_dual=pairs[1,0],only_comparator=pairs[0,1],neither=pairs[0,0])
        gains=[r for r in rows if r["dual_SR"] and not r["clio_SR"]]
        assert all(r["clio_category_instances"] is not None for r in rows)
        summary["clio_coverage"]=dict(no_category=sum(r["clio_category_instances"]==0 for r in rows),
            dual_wins_without_clio_category=sum(r["clio_category_instances"]==0 for r in gains),
            dual_wins_with_clio_category=sum(r["clio_category_instances"]>0 for r in gains),
            first_step_stop=sum(r["clio_steps"]==1 for r in rows))
    atomic_rows(out/"all-episodes.csv",rows)
    tmp=out/"comparison.tmp"
    tmp.write_text(json.dumps(summary,indent=2))
    tmp.replace(out/"comparison.json")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    collect(Path(os.environ["E"]))

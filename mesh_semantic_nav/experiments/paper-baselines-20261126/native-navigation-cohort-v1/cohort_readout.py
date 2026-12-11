"""Index real completed episodes from each independent controller on the two frozen splits."""
import csv
import gzip
import json
import math
import tempfile
from pathlib import Path
import stop_population as populations

P, E = populations.ROOT, populations.E
def write(path, fields, records):
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False,newline="",encoding="utf-8-sig") as f:
        t=Path(f.name)
        w=csv.DictWriter(f,fields); w.writeheader(); w.writerows(records)
    t.replace(path)

def records(method, dataset):
    layouts={"StopWatch":P/"stopwatch"/dataset/"stop-runs",
             "VLMaps":P/"prebuilt/results/vlmaps"/dataset/"episodes",
             "VLFM":P/"vlfm-belief/episodes"/dataset}
    if method in layouts:
        for p in layouts[method].glob("*/*.json.gz" if method=="StopWatch" else "*/*.json"):
            yield p
    if method=="OpenFrontier":
        native=P/"openfrontier/native-results"/dataset
        for phase in ["pilot","full"]:
            for p in (native/phase).glob("*/*.json"):
                if not p.name.endswith(".error.json"):yield p

def exceptions(method, dataset, expected, seen):
    if method=="VLMaps":
        files=(P/"prebuilt/errors"/dataset).glob("*/*.json")
    elif method=="OpenFrontier":
        files=(P/"openfrontier/native-results"/dataset).glob("*/*/*.error.json")
    else:
        return set()
    ids=set()
    for p in files:
        row=json.loads(p.read_bytes())
        key=row.get("key")
        if key in expected and key not in seen:ids.add(key)
    return ids

def imported_hssd():
    path=E/"official-run/association-ablation-v1/all-episodes.csv"
    with path.open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==1248
    return rows,path

def released(method, ds, phase):
    if method=="HSSD-released-policy":return True
    if method=="StopWatch":
        return (P/"stopwatch"/ds/("stop-pilot-passed.json" if phase=="pilot" else "full-metrics.json")).is_file()
    if method=="VLMaps":
        return (P/"prebuilt/results/vlmaps"/ds/("validated-pilot.json" if phase=="pilot" else "full-metrics.json")).is_file()
    if method=="VLFM":
        return (P/"vlfm-belief/results"/f"{ds}-{phase}.json").is_file()
    if method=="OpenFrontier":
        base=P/"openfrontier/native-results"/ds/phase
        for key in populations.keys(ds,phase):
            p=base/(key+".json")
            if not p.exists() or json.loads(p.read_bytes()).get("run_state")!="completed":return False
        return True
    return False

def main():
    out=P/"readout"; out.mkdir(exist_ok=True)
    sums=[]; items=[]; hssd, path=imported_hssd()
    for ds in ["hssd","mp3d"]:
        full=set(populations.keys(ds,"full")); pilot=set(populations.keys(ds,"pilot"))
        valid={r["key"] for r in hssd if r["shared_initial_geodesic"] and math.isfinite(float(r["shared_initial_geodesic"]))} if ds=="hssd" else full
        for method in (["HSSD-released-policy"] if ds=="hssd" else [])+["VLMaps","VLFM","StopWatch","HOV-SG","BeliefMapNav","OpenFrontier"]:
            seen={}
            if method=="HSSD-released-policy":
                for row in hssd:
                    assert row["official_ran"]=="True"
                    key=row["key"]; spl=float(row["official_SPL"]) if row["official_SPL"] else None
                    seen[key]=(int(float(row["official_SR"])),spl if spl is not None and math.isfinite(spl) else None,str(path.relative_to(E)))
            else:
                for p in records(method,ds):
                    with (gzip.open(p,"rt") if p.suffix==".gz" else p.open()) as f:r=json.load(f)
                    key=r["key"]
                    if p.parent.name+"/"+p.name.split(".")[0]!=key or key not in full:raise ValueError((method,key,p))
                    a=r["steps"] if method=="StopWatch" else r["actions"]
                    if not 0<len(a)<=500 or len(r["positions"])!=len(a)+1:raise ValueError(("invalid trajectory",key))
                    sr=int(r["success"]); score=r["spl"]
                    assert sr in (0,1) and (score is None or math.isfinite(score) and 0<=score<=1.00001)
                    if key in seen and seen[key][:2]!=(sr,score):raise ValueError(("pilot/full changed",method,key))
                    seen[key]=(sr,score,str(p.relative_to(E)))
            for key,(hit,spl,src) in seen.items():
                if key in valid and spl is None:raise ValueError(("missing required SPL",method,key))
                items.append(dict(dataset=ds,method=method,key=key,pilot=int(key in pilot),success=hit,spl=spl,source=src))
            for phase, expected in [("pilot",pilot),("full",full)]:
                done=expected.intersection(seen)
                failed=exceptions(method,ds,expected,seen)
                attempted=len(done)+len(failed)
                complete=done==expected and released(method,ds,phase)
                use=done.intersection(valid)
                hit=sum(seen[k][0] for k in done)
                sums.append(dict(dataset=ds,method=method,phase=phase,completed=len(done),unscored_errors=len(failed),
                                 finished_attempts=attempted,expected=len(expected),validated=complete,
                                 delivery_SR=hit/len(expected) if attempted==len(expected) else "",
                                 success_count=hit if done else "",valid_spl=len(use),SR=hit/len(expected) if complete else "",
                                 SPL=sum(seen[k][1] for k in use)/len(use) if complete and use else ""))
    write(out/"episode-index.csv",list(items[0]),items)
    write(out/"summary.csv",list(sums[0]),sums)
    for r in sums:
        if r["phase"]=="pilot":print(r["dataset"],r["method"],r["completed"],r["expected"],r["SR"],r["SPL"])

if __name__=="__main__":main()


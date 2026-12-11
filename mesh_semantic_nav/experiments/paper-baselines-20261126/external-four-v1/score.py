"""Audit paired raw trajectories against the original HSSD episode manifest and scorer."""
import csv
import json
import math
from pathlib import Path
from statistics import mean
from common import HERE,ROOT,CONFIG,scenes

def score(method,split):
    allowed=set((ROOT/"frozen/smoke-ids.txt").read_text().splitlines()) if split=="pilot" else None
    tasks={t["key"]:t for t in map(json.loads,(ROOT/"frozen/policy-inputs.jsonl").read_text().splitlines()) if allowed is None or t["key"] in allowed}
    assert len(tasks)==(12 if split=="pilot" else 1248)
    reference=ROOT/"official-run/association-ablation-v1/all-episodes.csv"
    with reference.open() as source: ref={r["key"]:r for r in csv.DictReader(source)}
    rows=[]
    folder=HERE/"runs"/method/split
    for p in sorted(folder.glob("*/*.json")):
        r=json.loads(p.read_bytes()); key=p.parent.name+"/"+p.stem; t=tasks[key]
        assert key==r["key"] and r["method"]==method and r["category"]==t["category"]
        assert math.dist(t["start_position"],r["positions"][0])<.01
        assert 1<=r["steps"]<=500 and len(r["actions"])==r["steps"]==len(r["positions"])-1
        assert r["success"]==float(r["actions"][-1]=="stop" and r["final_geodesic"] is not None and r["final_geodesic"]<.1)
        distance=sum(math.dist(a,b) for a,b in zip(r["positions"],r["positions"][1:]))
        assert abs(distance-r["length_m"])<.001
        expected=ref[key]["shared_initial_geodesic"]
        if expected:
            assert r["initial_geodesic"] is not None and abs(r["initial_geodesic"]-float(expected))<.0001
            assert r["spl"] is not None and abs(r["spl"]-r["success"]*float(expected)/max(float(expected),distance))<.0001
        else: assert r["initial_geodesic"] is None and r["spl"] is None
        rows.append(dict(key=key,category=r["category"],success=int(r["success"]),spl=r["spl"],distance_m=distance,
                         steps=r["steps"],stop_reason=r["stop_reason"],skeleton_ever_used=any(t.get("skeleton",False) for t in r["plan_trace"])))
    assert len({r["key"] for r in rows})==len(rows)
    if len(rows)!=len(tasks):raise ValueError(f"{method} {split} partial {len(rows)}/{len(tasks)}")
    dest=HERE/"results";dest.mkdir(exist_ok=True)
    with (dest/f"{method}-{split}.csv").open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    good=[r["spl"] for r in rows if r["spl"] is not None]
    result=dict(method=method,split=split,n=len(rows),hits=sum(r["success"] for r in rows),SR=mean(r["success"] for r in rows),
        SPL=mean(good) if good else None,spl_n=len(good),undefined=len(rows)-len(good),moved=sum(r["distance_m"]>.01 for r in rows),
        skeleton_used=sum(r["skeleton_ever_used"] for r in rows))
    result["functional_pass"]=result["moved"]>0 and (method!="hovsg" or result["skeleton_used"]>0)
    (dest/f"{method}-{split}.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
    return result

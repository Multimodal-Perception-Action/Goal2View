import csv
import fcntl
import gzip
import hashlib
import io
import itertools
import json
import math
import statistics
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parent
E=ROOT.parent
sys.path.insert(0,str(E/"pool-planner-cross-v1"))
from common import atomic, manifest, save, validate_run
GROUPS=dict(A="habitat",B="habitat",C="dual",D="dual")

def dump(file,rows):
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,rows[0].keys());writer.writeheader();writer.writerows(rows)
    atomic(file,buf.getvalue().encode())

def collect(ds,phase):
    rows=[];paired=[];scene_tot=defaultdict(list)
    for s,ids in manifest(ds)[phase].items():
        for i in ids:
            key=s+"/"+i
            r=json.loads(gzip.decompress((ROOT/"episodes"/ds/(key+".json.gz")).read_bytes()))
            assert r["key"]==key and set(r["methods"])==set(GROUPS)
            for m,source in GROUPS.items():
                t=r["methods"][m];p=r["pools"][source]
                validate_run(t,r["initial"])
                assert t["digest"]==p["digest"] and len(p["points"])==len(p["owners"])<=256
                row=dict(dataset=ds,scene=s,key=key,category=r["category"],method=m,
                    hit=t["success"],spl=t["spl"] if r["initial"] and r["initial"]>0 else None,
                    length_m=t["length_m"],steps=len(t["actions"]),reason=t["reason"],candidates=len(p["points"]),
                    feasible=int(bool(p["good_indices"])),selected=int(t["selected"]),plans=len(t["plans"]),
                    nonempty=int(bool(p["points"])),digest=p["digest"],pool_s=p["prep_s"],cached=int(p["cached"]),
                    exec_s=t["execution_s"])
                rows.append(row)
            b,d=r["methods"]["B"],r["methods"]["D"]
            paired.append(dict(dataset=ds,scene=s,key=key,b=b["success"],d=d["success"],
                spl_b=b["spl"] if r["initial"] and r["initial"]>0 else None,
                spl_d=d["spl"] if r["initial"] and r["initial"]>0 else None,
                b_m=b["length_m"],d_m=d["length_m"]))
            scene_tot[s].append(paired[-1])
    out={}
    for m in GROUPS:
        group=[r for r in rows if r["method"]==m]
        n=len(group)
        assert len({r["key"] for r in group})==n
        finite=[r["spl"] for r in group if r["spl"] is not None]
        out[m]=dict(n=n,hits=sum(r["hit"] for r in group),sr=statistics.mean(r["hit"] for r in group),
                    spl_n=len(finite),spl=statistics.mean(finite),actual_candidates=statistics.mean(r["candidates"] for r in group),
                    nonempty=sum(r["nonempty"] for r in group),has_official=sum(r["feasible"] for r in group),
                    selected_official=sum(r["selected"] for r in group),issued_plan=sum(r["plans"]>0 for r in group),
                    exec_mean_s=statistics.mean(r["exec_s"] for r in group))
        if phase=="pilot":assert any(r["length_m"]>.01 for r in group)
    from random import Random
    rng=Random(20261127);scenes=list(scene_tot)
    sums=[]
    for scene in scenes:
        entries=scene_tot[scene]; finite=[r for r in entries if r["spl_b"] is not None]
        sums.append([len(entries),sum(r["d"]-r["b"] for r in entries),len(finite),sum(r["spl_d"]-r["spl_b"] for r in finite)])
    sr=[];sp=[]
    for _ in range(10000):
        sample=[sums[rng.randrange(len(sums))] for __ in sums]
        n,k,v,x=map(sum,zip(*sample));sr.append(k/n)
        if v:sp.append(x/v)
    def interval(x):return [sorted(x)[int(q*(len(x)-1))] for q in (.025,.975)]
    both=[r for r in paired if r["b"] and r["d"]]
    out["B_D"]=dict(only_B=sum(r["b"]>r["d"] for r in paired),only_D=sum(r["d"]>r["b"] for r in paired),
        common=len(both),path_B=statistics.mean(r["b_m"] for r in both) if both else None,
        path_D=statistics.mean(r["d_m"] for r in both) if both else None,
        delta_SR_ci=interval(sr),delta_SPL_ci=interval(sp))
    save(ROOT/"readout"/(ds+"-"+phase+".json"),out)
    dump(ROOT/"readout"/(ds+"-"+phase+".csv"),rows)
    dump(ROOT/"readout"/(ds+"-"+phase+"-paired.csv"),paired)
    print(ds,phase,{m:out[m]["hits"] for m in GROUPS},flush=True)

def main():
    (ROOT/"logs").mkdir(exist_ok=True);(ROOT/"readout").mkdir(exist_ok=True)
    lock=(ROOT/"driver.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    scripts=[*ROOT.glob("*.py"),ROOT/"official/navmesh_utils.py",E/"mp3d-multifloor-v1/nav3d.py",
             E/"mp3d-multifloor-v1/surface.py",E/"known-mesh-external-v1/freeze-hssd.json",E/"known-mesh-external-v1/freeze-mp3d.json"]
    hashes={p.relative_to(E).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts}
    path=ROOT/"frozen.json"
    if path.exists():assert hashes==json.loads(path.read_bytes())
    else:save(path,hashes)
    def job(args):
        ds,scene,phase=args
        ids=manifest(ds)[phase][scene]
        if all((ROOT/"episodes"/ds/scene/(i+".json.gz")).exists() for i in ids):return
        with (ROOT/"logs"/(phase+"-"+ds+"-"+scene+".log")).open("a") as out:
            subprocess.run(["nice","-n","8","bash",str(E/"mp3d-objectnav-transfer-v1/stage.sh"),
                            str(ROOT/"run_factor.py"),ds,scene,phase],check=True,stdout=out,stderr=subprocess.STDOUT)
    for phase in ("pilot","full"):
        workloads=[[(ds,s,phase) for s in manifest(ds)[phase]] for ds in ("hssd","mp3d")]
        jobs=[j for p in itertools.zip_longest(*workloads) for j in p if j]
        with ThreadPoolExecutor(5) as pool:list(pool.map(job,jobs))
        for ds in ("hssd","mp3d"):collect(ds,phase)
        save(ROOT/(phase+"-passed.json"),{"phase":phase,"present":True})

if __name__=="__main__":main()


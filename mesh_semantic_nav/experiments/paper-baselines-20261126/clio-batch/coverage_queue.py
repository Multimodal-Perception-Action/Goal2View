"""Keep Clio's original denominator, including physically replayed undefined native SPL."""
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from functools import lru_cache

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
AUDIT=HERE/"hssd-audit-v1"
ORDINARY=HERE/"hssd-nav-v1/official-run/paired-v1/full/dual"
OUTPUT=AUDIT/"coverage"


@lru_cache(maxsize=6000)
def load_final_record(path):
    # Rating and trajectory files are written by atomic rename and treated as immutable.
    return json.loads(path.read_bytes())


def dump(name, value):
    out=OUTPUT/name
    tmp=out.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(out)


def classify(record, task, audit, is_special):
    if (record["key"]!=task["key"] or record["category"]!=task["category"] or
            record["method"]!="dual" or math.dist(record["positions"][0],task["start_position"])>=.01):
        raise ValueError("Frozen task mismatch: "+task["key"])
    if len(record["actions"])+1!=len(record["positions"]) or record["last_action"]!=record["actions"][-1]:
        raise ValueError("Incomplete execution: "+task["key"])
    success=record["success"]
    if success not in (0.,1.):
        raise ValueError("Missing native SR: "+task["key"])
    if is_special:
        initial=record["initial_geodesic"]
        if not audit or (audit["runtime"] is not None and audit["runtime"]>0) or (initial is not None and initial>0):
            raise ValueError("Audit did not establish undefined initial distance: "+task["key"])
        if record["status"]!="native_initial_distance_undefined":
            raise ValueError("Unexpected replay status")
    else:
        if audit and (audit["runtime"] is None or audit["runtime"]<=0):
            raise ValueError("Ordinary result conflicts with the pre-action audit: "+task["key"])
        base=record["initial_geodesic"]
        if not(base>0 and math.isfinite(base)):
            raise ValueError("Invalid finite run: "+task["key"])
        expected=float(record["last_action"]=="stop" and record["final_geodesic"]<.1)
        if expected!=success or abs(record["spl"]-success*base/max(base,record["length_m"]))>=.0001:
            raise ValueError("Native finite score mismatch: "+task["key"])
    spl=record["spl"]
    if spl is not None and (not math.isfinite(spl) or not 0<=spl<=1.00001):
        raise ValueError("Invalid reported SPL: "+task["key"])
    return success,spl


def publish(tasks):
    audit_dir=ROOT/"official-run/input-audit"
    audits={}
    for file in audit_dir.glob("*/benchmark-static.json"):
        rows=json.loads(file.read_bytes())
        scene=file.parent.name
        if {r["id"] for r in rows}!={t["episode"] for t in tasks if t["scene"]==scene}:
            raise ValueError("Partial scene audit: "+scene)
        for row in rows:
            audits[scene+"/"+row["id"]]=row
    statuses=[]
    candidates=set()
    existing=set(ORDINARY.glob("*/*.json"))
    existing.update((AUDIT/"official-run/paired-v1/full/dual").glob("*/*.json"))
    existing.update((AUDIT/"official-run/input-audit").glob("*/undefined-runs/dual/*.json"))
    mapped={f.parent.name for f in (HERE/"hssd-graph-v1").glob("*/result.json")}
    for task in tasks:
        key=task["key"];scene=task["scene"];name=task["episode"]+".json"
        regular=ORDINARY/scene/name
        finite=AUDIT/"official-run/paired-v1/full/dual"/scene/name
        undefined=AUDIT/"official-run/input-audit"/scene/"undefined-runs/dual"/name
        row=dict(key=key,category=task["category"],state="pending",native_success=None,native_spl=None,
                 steps=None,initial_native_geodesic=None,reference=bool(key in audits),record=None)
        found=[p for p in (regular,finite,undefined) if p in existing]
        if found:
            if undefined in found and len(found)!=1:
                raise ValueError("Conflicting undefined and finite branches: "+key)
            rec=load_final_record(found[0])
            if len(found)==2:
                other=load_final_record(found[1])
                if any(rec[field]!=other[field] for field in ("key","actions","positions","initial_geodesic","success","spl")):
                    raise ValueError("Disagreeing ordinary and replay records: "+key)
            success,spl=classify(rec,task,audits.get(key),found[0]==undefined)
            row.update(state="executed_native_spl_undefined" if spl is None else "executed_native_spl_defined",
                       native_success=success,native_spl=spl,steps=rec["steps"],initial_native_geodesic=rec["initial_geodesic"],
                       record=str(found[0].relative_to(HERE)))
        elif key in audits and scene in mapped:
            candidates.add(scene)
        statuses.append(row)
    done=[r for r in statuses if r["state"]!="pending"]
    finite=[r["native_spl"] for r in done if r["native_spl"] is not None]
    hits=sum(int(r["native_success"]) for r in done)
    complete=len(done)==len(tasks)
    summary=dict(method="Clio HSSD known-mesh adaptation",expected=len(tasks),actual=len(done),
                 pending=len(tasks)-len(done),native_successes=hits,native_spl_defined=len(finite),
                 native_spl_undefined=len(done)-len(finite),SR_all=hits/len(tasks) if complete else None,
                 SPL_all=sum(finite)/len(tasks) if complete and len(finite)==len(tasks) else None,
                 SR_on_executed=hits/len(done) if done else None,
                 SPL_on_defined_executed=sum(finite)/len(finite) if finite else None,
                 utc=time.strftime("%FT%TZ",time.gmtime()),ready_audits=sorted(candidates))
    path=OUTPUT/"all-original-episodes.csv"
    temp=path.with_suffix(".tmp")
    with temp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(statuses[0]))
        writer.writeheader();writer.writerows(statuses)
    temp.replace(path)
    dump("coverage-status.json",summary)
    return complete,candidates


def main():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock=open("/tmp/lijingxuan-clio-coverage-20261126.lock","a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    freeze=ROOT/"frozen"
    manifest=json.loads((freeze/"freeze.json").read_text())
    inputs=freeze/"policy-inputs.jsonl"
    if hashlib.sha256(inputs.read_bytes()).hexdigest()!=manifest["files_sha256"][inputs.name]:
        raise ValueError("Full task manifest changed")
    tasks=list(map(json.loads,inputs.read_text().splitlines()))
    if len({t["key"] for t in tasks})!=len(tasks) or len(tasks)!=manifest["episodes"]:
        raise ValueError("Invalid task count")
    errors={}
    retry_after={}
    while True:
        done,candidates=publish(tasks)
        dump("worker.json",{"pid":os.getpid(),"stage":"complete" if done else "polling","errors":errors})
        if done:
            return
        for scene in sorted(candidates):
            if time.time()<retry_after.get(scene,0):
                continue
            free=int(subprocess.check_output(["nvidia-smi","--id=1","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())
            if free<6000:
                break
            try:
                with (OUTPUT/(scene+"-recovery.log")).open("ab") as logger:
                    for mode in ("finite","undefined"):
                        dump("worker.json",{"pid":os.getpid(),"stage":mode,"scene":scene,"errors":errors})
                        subprocess.run([sys.executable,str(HERE/"replay_audited.py"),scene,mode],check=True,stdout=logger,stderr=subprocess.STDOUT)
                errors.pop(scene,None)
                print("recovered",scene,flush=True)
            except subprocess.CalledProcessError as e:
                errors[scene]=str(e)
                retry_after[scene]=time.time()+300
                print("needs retry",scene,str(e),flush=True)
        time.sleep(30)


if __name__=="__main__":
    main()

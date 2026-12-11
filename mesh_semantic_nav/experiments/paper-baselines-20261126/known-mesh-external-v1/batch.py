"""Validate a frozen pilot on each dataset before continuing the complete split."""
import collections
import concurrent.futures
import fcntl
import hashlib
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
E=ROOT.parent
OLD=E/"mp3d-objectnav-transfer-v1"
METHODS=("ok_robot","bim_view","dual_view")


def freeze(dataset):
    if dataset=="mp3d":
        f=json.loads((OLD/"frozen/freeze.json").read_bytes())
        data={k:f[k] for k in ("pilot","full")}
    else:
        keys=[json.loads(line)["key"] for line in (E/"frozen/policy-inputs.jsonl").read_text().splitlines()]
        pilot=(E/"frozen/smoke-ids.txt").read_text().splitlines()
        data={}
        for group,items in [("pilot",pilot),("full",keys)]:
            by=collections.defaultdict(list)
            for key in items:
                scene,i=key.split("/")
                by[scene].append(i)
            data[group]=dict(by)
    assert sum(map(len,data["pilot"].values()))==12
    assert sum(map(len,data["full"].values()))=={"hssd":1248,"mp3d":2195}[dataset]
    for s,ids in data["full"].items():assert len(ids)==len(set(ids))
    assert all(set(ids)<=set(data["full"][s]) for s,ids in data["pilot"].items())
    path=ROOT/("freeze-"+dataset+".json")
    raw=json.dumps(data,sort_keys=True,indent=2).encode()
    if path.exists():assert raw==path.read_bytes()
    else:path.write_bytes(raw)
    return data,hashlib.sha256(raw).hexdigest()


def summarize(dataset,phase,scene_ids,sha):
    rows=[]
    for scene,ids in scene_ids.items():
        for i in ids:
            row=json.loads((ROOT/"results"/dataset/scene/(i+".json")).read_bytes())
            assert row["key"]==scene+"/"+i
            for m in METHODS:
                r=row["methods"][m]
                assert len(r["positions"])==1+len(r["actions"]) and 1<=len(r["actions"])<=500
                assert r["success"]==int(r["actions"][-1]==0 and r["final"] is not None and r["final"]<.1)
            rows.append(row)
    summary={"phase":phase,"dataset":dataset,"episodes":len(rows),"freeze_sha256":sha,"methods":{}}
    for m in METHODS:
        results=[r["methods"][m] for r in rows]
        spl=[r["spl"] for r in results if r["spl"] is not None]
        hits=sum(r["success"] for r in results)
        summary["methods"][m]=dict(hits=hits,sr=hits/len(results),spl=sum(spl)/len(spl) if spl else None,
            spl_n=len(spl),moved=sum(r["length_m"]>.01 for r in results),
            reasons=dict(collections.Counter(r["reason"] for r in results)))
    assert all(v["moved"]>0 for v in summary["methods"].values())
    summary["paired"]={}
    for a,b in itertools.combinations(METHODS,2):
        summary["paired"][a+" vs "+b]=dict(collections.Counter(
            str(row["methods"][a]["success"])+str(row["methods"][b]["success"]) for row in rows))
    p=ROOT/"results"/dataset/(phase+"-summary.json")
    p.write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


def main(dataset):
    logs=ROOT/"logs"
    logs.mkdir(exist_ok=True)
    lock=(logs/(dataset+".lock")).open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    data,sha=freeze(dataset)
    for phase in ("pilot","full"):
        def run(scene):
            with (logs/(dataset+"-"+scene+"-"+phase+".log")).open("a") as log:
                subprocess.run(["bash",str(OLD/"stage.sh"),str(ROOT/"run_scene.py"),dataset,scene,phase],
                               cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT,check=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(run,data[phase]))
        summarize(dataset,phase,data[phase],sha)
if __name__=="__main__":main(sys.argv[1])

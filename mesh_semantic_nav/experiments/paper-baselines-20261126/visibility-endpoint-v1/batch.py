"""Stage gates and durable per-episode output. Workers never change other users' jobs."""
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
OUT=Path(__file__).resolve().parent
E=OUT.parent

def check_outputs(phase,keys):
    split="blind" if phase=="blind" else "val"
    for k in keys:
        d=json.loads((OUT/"runs"/split/(k+".json")).read_bytes())
        assert set(d)=={"original","select","stop","both"}
        for m,row in d.items():
            assert row["key"]==k and row["method"]==m and len(row["positions"])==row["steps"]+1==len(row["actions"])+1
        if split=="val":assert d["original"]["verified_archive"]

def execute(phase,keys):
    remaining=sorted({k.split("/")[0] for k in keys if not (OUT/"runs"/("blind" if phase=="blind" else "val")/(k+".json")).exists()})
    cores=sorted(os.sched_getaffinity(0))
    lanes=int(os.environ.get("VIS_LANES","8"))
    devices=[1,6,7,4]
    def lane(i):
        for scene in remaining[i::lanes]:
            env=os.environ.copy();env["VIS_GPU"]=str(devices[i%len(devices)])
            log=OUT/"logs"/(phase+"-"+scene+".log")
            runner="blind_eval.py" if phase=="blind" else "evaluate.py"
            args=["taskset","-c",",".join(str(c) for c in cores[3*i:3*i+3]),sys.executable,"-u",str(OUT/runner),phase,scene]
            with log.open("a") as f:
                result=subprocess.run(args,env=env,cwd=os.environ["L"],stdout=f,stderr=subprocess.STDOUT)
            if result.returncode:raise RuntimeError(str(log)+" exit "+str(result.returncode))
            print("SCENE",phase,scene,flush=True)
    with ThreadPoolExecutor(max_workers=lanes) as pool:
        futures=[pool.submit(lane,i) for i in range(lanes)]
        for f in as_completed(futures):f.result()
    check_outputs(phase,keys)
    print("GATE OK",phase,len(keys),flush=True)

def main():
    (OUT/"logs").mkdir(exist_ok=True)
    hashes={p:hashlib.sha256((OUT/p).read_bytes()).hexdigest() for p in ["mesh_views.py","policy.py","evaluate.py"]}
    freeze=OUT/"rule_hashes.json"
    if freeze.exists():assert json.loads(freeze.read_bytes())==hashes
    else:freeze.write_text(json.dumps(hashes,indent=2))
    def keys(path):
        with path.open(encoding="utf-8-sig") as f:return [r["key"] for r in csv.DictReader(f)]
    pilot=keys(E/"hov-dual-replay-v1/discordant_71.csv")
    full=keys(E/"external-four-v1/results/paired-1248.csv")
    assert len(set(pilot))==71 and len(set(full))==1248 and set(pilot)<=set(full)
    phase=sys.argv[1]
    if phase=="val":
        execute("pilot",pilot)
        execute("full",full)
    elif phase=="blind":
        manifest=json.loads((OUT/"blind/tasks.json").read_bytes())
        assert not(set(manifest)&{k.split("/")[0] for k in full})
        execute("blind",[s+"/"+k for s,ids in manifest.items() for k in ids])
    else:raise ValueError(phase)
if __name__=="__main__":main()

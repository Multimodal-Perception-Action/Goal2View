"""Resume the 2 native VLFM lanes only after the local vision stack is operational."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import datetime
import json
import os
import socket
import subprocess
import time

D = Path(__file__).resolve().parent
E = D.parents[1]
N = Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/vlfm-belief")
PORTS=(36271,36272,36273,36274)
WEIGHTS=[N/"weights"/f for f in ("groundingdino_swint_ogc.pth","yolov7-e6e.pt","blip2_pretrained.pth","eva_vit_g.pth")]
def timestamp(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,rec):
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(".new")
    temp.write_text(json.dumps(dict(time=timestamp(),**rec),indent=2))
    temp.replace(p)
def listening(port):
    try:
        with socket.create_connection(("127.0.0.1",port),.3): return True
    except OSError: return False
def lane(ds,gpu):
    state=D/"status"/(ds+".json")
    sizes={"hssd":1248,"mp3d":2195}
    for phase, count in (("pilot",12),("full",sizes[ds])):
        save(state,dict(dataset=ds,phase=phase,status="running",expected=count))
        output=D/"logs"/(ds+"-"+phase+"-native.log")
        with output.open("a") as log:
            proc=subprocess.run(["bash",str(D/"lane.sh"),"VLFM",str(D/"native_eval.py"),ds,phase],
                 stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,NATIVE_DEVICE=str(gpu)),check=False)
        if proc.returncode:
            save(state,dict(dataset=ds,phase=phase,status="runtime_error",exit_code=proc.returncode,log=str(output)))
            return
        records=[]
        if ds=="mp3d":
            by_scene=json.loads((E/"mp3d-objectnav-transfer-v1/frozen/freeze.json").read_bytes())[phase]
            ids=[s+"/"+i for s,ids in by_scene.items() for i in ids]
        elif phase=="pilot":
            ids=(E/"frozen/smoke-ids.txt").read_text().splitlines()
        else:
            ids=[json.loads(line)["key"] for line in (E/"frozen/policy-inputs.jsonl").read_text().splitlines()]
        if len(set(ids))!=count or len(ids)!=count:
            raise RuntimeError("Frozen scope mismatch")
        for key in ids:
            p=D/"episodes"/ds/(key+".json")
            if not p.exists(): break
            row=json.loads(p.read_bytes())
            assert row["key"]==key and row["actions"] and row["success"] in (0,1)
            records.append(row)
        if len(records)!=count:
            save(state,dict(dataset=ds,status="incomplete",phase=phase,recorded=len(records),expected=count))
            return
        splits=[r["spl"] for r in records if r["spl"] is not None]
        score=dict(dataset=ds,phase=phase,status="completed",expected=count,recorded=len(records),
            sr=sum(r["success"] for r in records)/len(records),spl=sum(splits)/len(splits) if splits else None,spl_n=len(splits))
        save(D/"results"/(ds+"-"+phase+".json"),score)
        save(state,score)
def main():
    from fcntl import flock,LOCK_EX,LOCK_NB
    lock=(D/"cohort.lock").open("a")
    flock(lock,LOCK_EX|LOCK_NB)
    while not all(listening(p) for p in PORTS):
        blocked=[p for p in PORTS if not listening(p)]
        save(D/"status"/"dependencies.json",dict(status="waiting",missing_ports=blocked,missing_weights=[p.name for p in WEIGHTS if not p.is_file()]))
        time.sleep(30)
    save(D/"status"/"dependencies.json",dict(status="ready",ports=PORTS))
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda x:lane(*x), [("hssd",2),("mp3d",3)]))
if __name__=="__main__":main()

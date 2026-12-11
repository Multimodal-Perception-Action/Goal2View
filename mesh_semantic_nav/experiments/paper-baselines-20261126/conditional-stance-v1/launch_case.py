import fcntl
import hashlib
import itertools
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from paths_case import *
from gate import should_rerank
from readout_case import run as summarize

def work(job):
    ds,scene,phase=job
    log=ROOT/"logs"/(phase+"-"+ds+"-"+scene+".log")
    with log.open("a") as f:
        subprocess.run(["nice","-n","8","bash",str(E/"mp3d-objectnav-transfer-v1/stage.sh"),
                        str(ROOT/"conditional_rollout.py"),ds,scene,phase],check=True,stdout=f,stderr=subprocess.STDOUT)

def main():
    lock=(ROOT/"job.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (ROOT/"logs").mkdir(exist_ok=True)
    assert not should_rerank(None) and [should_rerank(i) for i in range(9)]==[True]*5+[False]*4
    sources=list(ROOT.glob("*.py"))+[ALWAYS/"stance.py",ALWAYS/"evaluate_stance.py",ALWAYS/"full-episodes.csv",
            ALWAYS/"cohort.json",ALWAYS/"replay_gate.py",REPAIR/"cycle_stop.py",REPAIR/"evaluate_new.py"]
    for ds in ("hssd","mp3d"):
        sources.extend([E/"known-mesh-external-v1"/("freeze-"+ds+".json"),BASE/"pools-exact"/"readout"/(ds+"-full.csv")])
    hashes={str(p.relative_to(E)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    freeze=ROOT/"frozen-hashes.json"
    if freeze.exists():assert hashes==json.loads(freeze.read_bytes())
    else:save(freeze,hashes)
    for phase in ("pilot","full"):
        queues=[[(ds,s,phase) for s in jobs(ds,phase)] for ds in ("hssd","mp3d")]
        ordered=[job for pair in itertools.zip_longest(*queues) for job in pair if job]
        with ThreadPoolExecutor(12) as q:list(q.map(work,ordered))
        summarize(phase)

if __name__=="__main__":main()


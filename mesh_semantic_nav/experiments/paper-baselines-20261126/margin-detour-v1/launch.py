import fcntl
import hashlib
import itertools
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from readout import summarize
from context_run import *

def main():
    lock=(ROOT/"runner.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert (ROOT/"diagnosis.json").is_file()
    files=list(ROOT.glob("*.py")) + [ROOT/"hssd-replay.csv", PREV/"full-episodes.csv", PREV/"frozen-hashes.json"]
    for name in json.loads((PREV/"frozen-hashes.json").read_bytes()): files.append(E/name)
    hashes={str(p.relative_to(E)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    prior=ROOT/"frozen.json"
    if prior.exists(): assert hashes==json.loads(prior.read_bytes())
    else: save(prior,hashes)
    def work(job):
        ds,scene,phase=job
        with (ROOT/"logs"/(phase+"-"+ds+"-"+scene+".log")).open("a") as f:
            subprocess.run(["nice","-n","8","bash",str(E/"mp3d-objectnav-transfer-v1/stage.sh"),str(ROOT/"rollout.py"),
                            ds,scene,phase],check=True,stdout=f,stderr=subprocess.STDOUT)
    for phase in ("pilot","full"):
        queues=[[(ds,s,phase) for s in phase_jobs(ds,phase)] for ds in ("hssd","mp3d")]
        sequence=[job for pair in itertools.zip_longest(*queues) for job in pair if job]
        with ThreadPoolExecutor(12) as q: list(q.map(work,sequence))
        summarize(phase)

if __name__=="__main__": main()


import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/"mp3d-objectnav-transfer-v1"
phase=sys.argv[1]
if phase not in ("diagnose","replay","full"):raise ValueError(phase)
manifest=json.loads((ROOT/"manifest.json").read_bytes())["tasks"]
cpus=sorted(os.sched_getaffinity(0))
def launch(pair):
    j,scene=pair
    affinity=",".join(str(c) for c in cpus[2*j:2*j+2])
    with (ROOT/"logs"/(phase+"-"+scene+".log")).open("a") as log:
        subprocess.run(["nice","-n","8","taskset","-c",affinity,"bash",str(OLD/"stage.sh"),str(ROOT/"run.py"),scene,phase],stdout=log,stderr=log,check=True)
with (ROOT/(phase+".lock")).open("a") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with concurrent.futures.ThreadPoolExecutor(max_workers=11) as pool:
        futures=[pool.submit(launch,pair) for pair in enumerate(sorted(manifest))]
        for f in concurrent.futures.as_completed(futures):f.result()
    print(phase,"complete",flush=True)

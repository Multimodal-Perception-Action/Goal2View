"""Retry a failed local actor with a prevalidated KV layout and the complete history."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

P = Path(__file__).resolve().parent
GPU = {"mp3d":(7,6),"hssd":(5,4)}
def running(dataset, phase):
    for d in Path("/proc").glob("[0-9]*"):
        try:
            if d.stat().st_uid!=os.getuid(): continue
            v=(d/"cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if len(v)>=4 and os.fsencode(P/"native_stop_eval.py") in v and dataset.encode() in v and phase.encode() in v:
            return True
    return False

def memory():
    s=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free","--format=csv,noheader,nounits"],text=True)
    return dict(tuple(map(int,line.split(","))) for line in s.splitlines())

def tick(dataset):
    d=P/"stopwatch"/dataset
    d.mkdir(exist_ok=True)
    if (d/"full-metrics.json").is_file(): return
    phase="full" if (d/"stop-pilot-passed.json").is_file() else "pilot"
    if running(dataset,phase):return
    passed=P/"stopwatch/kernel-parity-v1/pilot-metrics.json"
    if not passed.is_file():return
    pair=json.loads(passed.read_text())
    if not (pair.get("identical_actions_and_text") and pair.get("identical_positions")):return
    logroot=P/"stopwatch/logs"
    logs=sorted(logroot.glob(f"{dataset}-{phase}-*.log"),key=lambda p:p.stat().st_mtime,reverse=True)
    if logs:
        previous=logs[0]
        with previous.open("rb") as f:
            f.seek(max(0,previous.stat().st_size-32000)); lines=f.read().decode(errors="replace")
        if "out of memory" not in lines.lower() or "direct-cache" in previous.name:return
    elif phase != "full":
        return
    primary,policy=GPU[dataset]
    free=memory()
    # Room for actual 128/500-step histories. Other users keep their current allocations.
    if free[primary] < 23500 or free[policy]<7200:return
    stamp=time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())
    log=logroot/f"{dataset}-{phase}-direct-cache-{stamp}.log"
    env=os.environ.copy()
    env.update(STOP_GPU=str(primary),STOP_POLICY_GPU=str(policy),VIS_GPU="4",
               STOP_DIRECT_CACHE="1",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    with log.open("xb") as f:
        p=subprocess.Popen(["bash",str(P.parent/"mp3d-objectnav-transfer-v1/stage.sh"),
            str(P/"native_stop_eval.py"),dataset,phase],env=env,stdin=subprocess.DEVNULL,
            stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    print("RETRIED",dataset,phase,p.pid,free,log,flush=True)

if __name__=="__main__":
    lock=(P/"stopwatch/recovery.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        for ds in GPU: tick(ds)
        if all((P/"stopwatch"/d/"full-metrics.json").exists() for d in GPU): break
        time.sleep(90)


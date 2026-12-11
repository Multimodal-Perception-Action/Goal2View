"""Hand over undispatched buildings while keeping the frozen evaluator and running jobs intact."""
import concurrent.futures
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]; E=ROOT.parent
sys.path.insert(0,str(E/"pool-planner-cross-v1"))
from common import manifest

def process(pid):
    stat=Path("/proc")/str(pid)/"stat"
    if not stat.exists():return None
    raw=stat.read_text().split(") ",1)[1].split()
    return (raw[0],raw[19])
def watched(pid,start):
    status=process(pid)
    return status and status[1]==start and status[0]!="Z"
def watchdog(parent,parent_start,driver,driver_start):
    while watched(parent,parent_start) and watched(driver,driver_start):
        time.sleep(8)
    if watched(driver,driver_start) and process(driver)[0].upper()=="T":
        os.kill(driver,signal.SIGCONT)
def main(driver,cap=8):
    target=Path("/proc")/str(driver)
    assert target.resolve().stat().st_uid==os.getuid() and (target/"cwd").resolve()==ROOT
    assert b"dispatch_factor.py" in (target/"cmdline").read_bytes().split(b"\0")
    assert (ROOT/"pilot-passed.json").exists() and not (ROOT/"full-passed.json").exists()
    lock=(ROOT/"accelerated.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for path,sha in json.loads((ROOT/"frozen.json").read_bytes()).items():
        assert hashlib.sha256((E/path).read_bytes()).hexdigest()==sha
    driver_start=process(driver)[1]; mine=process(os.getpid())[1]
    subprocess.Popen([sys.executable,__file__,"watch",str(os.getpid()),mine,str(driver),driver_start],
                     start_new_session=True,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    os.kill(driver,signal.SIGSTOP)
    try:
        for _ in range(100):
            if process(driver)[0].upper()=="T":break
            time.sleep(.05)
        assert process(driver)[0].upper()=="T"
        # job() opens the original scene's log before it spawns its process.
        # All previous or active claims are excluded until the original dispatcher resumes.
        workloads=[]
        for ds in ("hssd","mp3d"):
            tasks=manifest(ds)["full"]
            queue=[(ds,scene,ids) for scene,ids in tasks.items() if not (ROOT/"logs"/f"full-{ds}-{scene}.log").exists()]
            workloads.append(queue)
        pending=[j for p in itertools.zip_longest(*workloads) for j in p if j]
        (ROOT/"accelerated-claims.json").write_text(json.dumps([(ds,s) for ds,s,_ in pending],indent=2))
        def execute(job):
            ds,s,ids=job
            if all((ROOT/"episodes"/ds/s/(i+".json.gz")).exists() for i in ids):return
            with (ROOT/"logs"/f"accelerated-{ds}-{s}.log").open("a") as out:
                subprocess.run(["nice","-n","12","bash",str(E/"mp3d-objectnav-transfer-v1/stage.sh"),
                                str(ROOT/"run_factor.py"),ds,s,"full"],check=True,stdout=out,stderr=subprocess.STDOUT)
            assert all((ROOT/"episodes"/ds/s/(i+".json.gz")).exists() for i in ids)
            print(ds,s,"done",flush=True)
        active=set()
        # At initial handover the original driver holds up to five workers. Reserve all five
        # until their processes exit, then release the slots. Explicit futures prevent races at start.
        initial=set()
        for proc in Path("/proc").iterdir():
            if not proc.name.isdigit():continue
            try:args=(proc/"cmdline").read_bytes().split(b"\0")
            except (FileNotFoundError,PermissionError,ProcessLookupError):continue
            if os.fsencode(ROOT/"run_factor.py") in args:initial.add((int(proc.name),process(int(proc.name))[1]))
        with concurrent.futures.ThreadPoolExecutor(cap) as pool:
            while pending or active:
                external=sum(bool(watched(pid,start)) for pid,start in initial)
                available=cap-external-len(active)
                while available>0 and pending:
                    active.add(pool.submit(execute,pending.pop(0)));available-=1
                if active:
                    done,active=concurrent.futures.wait(active,timeout=2,return_when=concurrent.futures.FIRST_COMPLETED)
                    for result in done:result.result()
                elif pending:time.sleep(2)
    finally:
        if watched(driver,driver_start):os.kill(driver,signal.SIGCONT)
if __name__=="__main__":
    if sys.argv[1]=="watch":watchdog(int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),sys.argv[5])
    else:main(int(sys.argv[1]),int(sys.argv[2]))


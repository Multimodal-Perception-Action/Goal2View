import fcntl
import hashlib
import itertools
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from paths_run import *
from readout import run as readout

def work(job):
    ds,s,phase=job
    log=ROOT/"logs"/(phase+"-"+ds+"-"+s+".log")
    with log.open("a") as out:
        subprocess.run(["nice","-n","8","bash",str(E/"mp3d-objectnav-transfer-v1/stage.sh"),
                        str(ROOT/"evaluate_stance.py"),ds,s,phase],check=True,stdout=out,stderr=subprocess.STDOUT)

def main():
    lock=(ROOT/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert (ROOT/"diagnosis-passed.json").is_file()
    deps=[*ROOT.glob("*.py"),REPAIR/"cycle_stop.py",REPAIR/"evaluate_new.py",REPAIR/"full-paired.csv",
          BASE/"pool_run.py", BASE/"pools-exact/full-passed.json",E/"known-mesh-external-v1/run_scene.py"]
    for ds in ("hssd","mp3d"):
        deps.extend([E/"known-mesh-external-v1"/("freeze-"+ds+".json"),BASE/"pools-exact/readout"/(ds+"-full.csv")])
    frozen={str(p.relative_to(E)):hashlib.sha256(p.read_bytes()).hexdigest() for p in deps}
    path=ROOT/"frozen-code.json"
    if path.is_file():assert json.loads(path.read_bytes())==frozen
    else:save(path,frozen)
    for phase in ("pilot","full"):
        queues=[[(ds,s,phase) for s in jobs(ds,phase)] for ds in ("hssd","mp3d")]
        plan=[j for p in itertools.zip_longest(*queues) for j in p if j]
        with ThreadPoolExecutor(10) as ex:list(ex.map(work,plan))
        readout(phase)

if __name__=="__main__":main()


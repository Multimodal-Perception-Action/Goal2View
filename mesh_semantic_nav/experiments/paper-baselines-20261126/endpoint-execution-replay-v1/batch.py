from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import itertools
import subprocess
import sys
from io_data import *


def submit(job):
    mode,ds,scene,phase=job
    script="diagnose.py" if mode=="diagnosis" else "evaluate_new.py"
    args=[scene] if mode=="diagnosis" else [ds,scene,phase]
    path=ROOT/"logs"/(mode+"-"+phase+"-"+ds+"-"+scene+".log")
    with path.open("a") as f:
        subprocess.run(["nice","-n","8","bash",str(E/"mp3d-objectnav-transfer-v1/stage.sh"),str(ROOT/script),*args],
                       stdout=f,stderr=subprocess.STDOUT,check=True)


def main(mode,n):
    (ROOT/"logs").mkdir(exist_ok=True)
    lock=(ROOT/(mode+".lock")).open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if mode=="diagnosis":
        jobs=[(mode,"hssd",s,"all") for s in sorted({k.split("/")[0] for k in targets()})]
        with ThreadPoolExecutor(n) as q:list(q.map(submit,jobs))
        assert all(record_path(mode,"hssd",k).exists() for k in targets())
        save(ROOT/"diagnosis-passed.json",{"n":125,"methods":2})
    else:
        require=ROOT/"diagnosis-passed.json"
        assert require.exists(), require
        for phase in ("pilot","full"):
            tasks=[]
            for ds in ("hssd","mp3d"):
                tasks.append([(mode,ds,s,phase) for s in experiment_ids(ds,phase)])
            jobs=[j for group in itertools.zip_longest(*tasks) for j in group if j]
            with ThreadPoolExecutor(n) as q:list(q.map(submit,jobs))
            subprocess.run([sys.executable,str(ROOT/"analyze.py"),phase],check=True)
            print(phase,"passed",flush=True)


if __name__=="__main__":main(sys.argv[1],int(sys.argv[2]))


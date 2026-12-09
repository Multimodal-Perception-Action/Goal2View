import fcntl
import itertools
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from fixed_paths import *
from summarize_fixed import summarize

def main():
    lock=(ROOT/"job.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (ROOT/"logs").mkdir(exist_ok=True)
    files=[ROOT/p for p in ("run_fixed.py","fixed_paths.py","run_batch.py","summarize_fixed.py")]
    files += [SOURCE/"run_scene.py",SOURCE/"endpoints.py",SOURCE/"mapg_component/score.py",REPAIR/"evaluate_new.py",REPAIR/"cycle_stop.py",
              CONDITIONAL/"gate.py",STANCE/"stance.py",STANCE/"replay_gate.py",CROSS/"pool_run.py",CROSS/"exact_labels.py",
              E/"mp3d-multifloor-v1/surface.py",SOURCE/"freeze-hssd.json",SOURCE/"freeze-mp3d.json"]
    current={str(p.relative_to(E)):sha(p.read_bytes()) for p in files}
    target=ROOT/"frozen.json"
    if target.exists():assert json.loads(target.read_bytes())==current
    else: save(target,current)
    for phase in ("pilot","full"):
        if (ROOT/(phase+"-passed.json")).exists():continue
        plans=[[(ds,s) for s,ids in manifest(ds)[phase].items() if any(not record(ds,s+"/"+i).exists() for i in ids)]
               for ds in ("hssd","mp3d")]
        tasks=[v for a in itertools.zip_longest(*plans) for v in a if v]
        def work(t):
            ds,s=t
            with (ROOT/"logs"/(phase+"-"+ds+"-"+s+".log")).open("a") as stream:
                env=os.environ.copy()
                env.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
                subprocess.run(["nice","-n","10","bash",str(E/"mp3d-objectnav-transfer-v1/stage.sh"),
                                str(ROOT/"run_fixed.py"),ds,s,phase],check=True,stdout=stream,stderr=subprocess.STDOUT,env=env)
        with ThreadPoolExecutor(5) as queue:list(queue.map(work,tasks))
        summarize(phase)
if __name__=="__main__":main()


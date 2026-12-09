import csv
import fcntl
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

D=Path(__file__).resolve().parent
E=D.parent

def keys(phase):
    if phase=="pilot":
        return (E/"frozen/smoke-ids.txt").read_text().splitlines()
    with (E/"external-four-v1/results/paired-1248.csv").open(encoding="utf-8-sig") as f:
        return [r["key"] for r in csv.DictReader(f)]

def main():
    lock=(D/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cpus=sorted(os.sched_getaffinity(0))
    gpus=os.environ.get("MATCH_GPUS","1,6,7").split(",")
    lanes=min(8,len(cpus)//2)
    for phase,n in [("pilot",12),("full",1248)]:
        cohort=keys(phase)
        assert len(set(cohort))==len(cohort)==n
        scenes=sorted({k.split("/")[0] for k in cohort if not (D/"runs"/(k+".json.gz")).exists()})
        def worker(i):
            for scene in scenes[i::lanes]:
                with (D/(phase+"-"+scene+".log")).open("a") as log:
                    cmd=["taskset","-c",",".join(map(str,cpus[2*i:2*i+2])),sys.executable,"-u",str(D/"matched.py"),phase,scene]
                    subprocess.run(cmd,cwd=os.environ["L"],env={**os.environ,"VIS_GPU":gpus[i%len(gpus)]},stdout=log,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(max_workers=lanes) as pool:
            list(pool.map(worker,range(lanes)))
        successes={}; graph=0
        for k in cohort:
            with gzip.open(D/"runs"/(k+".json.gz"),"rt") as f:
                rows=json.load(f)
            if phase=="pilot":
                assert len(rows)==8 and all(rows[c]["archive_match"] for c in ("grid_original","grid_select","grid_stop","grid_both","skeleton_original"))
            for m in ("skeleton_stop","skeleton_both","skeleton_select"):
                r=rows[m]
                assert r["key"]==k and r["steps"]==len(r["actions"])==len(r["positions"])-1
                successes[m]=successes.get(m,0)+r["success"]
                graph+=sum(int(t.get("skeleton",False)) for t in r["trace"])
        assert graph>0
        if phase=="pilot":assert all(successes.values())
        print("PASS",phase,n,successes,"skeleton plans",graph,flush=True)
if __name__=="__main__":main()


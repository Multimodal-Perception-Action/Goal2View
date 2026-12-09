"""Small-sample gate, resumable map building and limited parallel episode evaluation."""
import argparse,fcntl,json,os,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from common import HERE,ROOT,scenes
from score import score

def main():
    p=argparse.ArgumentParser()
    p.add_argument("method",choices=["vlmaps","conceptgraphs","ovsg","hovsg"])
    args=p.parse_args();m=args.method
    lock=(HERE/"logs"/(m+"-queue.lock")).open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def run_scene(s,split):
        with (HERE/"logs"/(m+"-"+split+"-"+s+".log")).open("ab") as log:
            subprocess.run([sys.executable,"-u",str(HERE/"evaluate.py"),s,m,"--split",split],stdout=log,stderr=subprocess.STDOUT,check=True)
    for split in ("pilot","full"):
        group=scenes(split)
        missing=m!="hovsg" and any(not (HERE/"maps"/m/(s+".json")).is_file() for s in group)
        builder=None
        if missing:
            log=(HERE/"logs"/(m+"-"+split+"-maps.log")).open("ab")
            builder=subprocess.Popen(["bash",str(HERE/"build.sh"),m,split],stdout=log,stderr=subprocess.STDOUT)
        pending=set(group);jobs={}
        with ThreadPoolExecutor(max_workers=2 if split=="full" else 1) as ex:
            while pending or jobs:
                for job,s in list(jobs.items()):
                    if job.done():job.result();jobs.pop(job);print(m,split,s,"complete",flush=True)
                if builder is not None and builder.poll() not in (None,0):raise RuntimeError(f"{m} map build failed, inspect log")
                for s in sorted(pending):
                    if len(jobs)>=2:break
                    if m!="hovsg" and not (HERE/"maps"/m/(s+".json")).is_file():continue
                    available=int(subprocess.check_output(["nvidia-smi","--id=1","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())
                    if available<5000: break
                    jobs[ex.submit(run_scene,s,split)]=s;pending.remove(s)
                if pending or jobs:time.sleep(2)
        if builder is not None and builder.wait()!=0:raise RuntimeError("map builder failed")
        result=score(m,split)
        if split=="pilot" and not result["functional_pass"]:print("Pilot did not demonstrate executable navigation",flush=True);return
if __name__=="__main__":main()

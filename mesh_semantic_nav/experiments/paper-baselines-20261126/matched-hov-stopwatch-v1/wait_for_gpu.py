"""Resume frozen runs when shared GPUs have headroom. Never signal other GPU processes."""
from pathlib import Path
import datetime
import fcntl
import os
import subprocess
import sys
import time

D=Path(__file__).resolve().parent

def gpu_pair(primary_mb, policy_mb, single_mb):
    raw=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free","--format=csv,noheader,nounits"],text=True)
    ranks=sorted(((int(f),int(i)) for i,f in (line.split(",") for line in raw.splitlines())),reverse=True)
    if ranks[0][0]>=single_mb:
        return (ranks[0][1],ranks[0][1]),ranks[:2]
    if len(ranks)>1 and ranks[0][0]>=primary_mb and ranks[1][0]>=policy_mb:
        return (ranks[0][1],ranks[1][1]),ranks[:2]
    return None,ranks[:2]

def main():
    with (D/"stop-queue.lock").open("r+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for phase in ("pilot","full"):
            if (D/"results"/("stop-"+phase)/"metrics.json").is_file():
                continue
            # The two checkpoints occupy 4 and 8.3 GiB respectively. Start the
            # pilot with the incremental KV implementation and raise headroom
            # on actual memory failures, keeping all completed episodes.
            minimum_policy,minimum_perception,minimum_single=10000,19968,35000
            last_notice=0
            while True:
                pair,ranks=gpu_pair(minimum_perception,minimum_policy,minimum_single)
                if not pair:
                    if time.monotonic()-last_notice>=300 or last_notice==0:
                        print("WAIT_GPU",phase,ranks,"need MiB",minimum_perception,minimum_policy,"or",minimum_single,flush=True)
                        last_notice=time.monotonic()
                    time.sleep(45)
                    continue
                now=datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S")
                out=D/("stop-"+phase+"-"+now+".log")
                env=dict(os.environ,STOP_GPU=str(pair[0]),STOP_POLICY_GPU=str(pair[1]),VIS_GPU=str(pair[0]),
                         PYTHONUNBUFFERED="1",HF_HUB_DISABLE_PROGRESS_BARS="1",TQDM_DISABLE="1")
                print("LAUNCH",phase,out.name,pair,ranks,flush=True)
                with out.open("x") as f:
                    child=subprocess.run([env["PY"],"-u",str(D/"stop_eval.py"),phase],env=env,cwd=env["L"],stdout=f,stderr=subprocess.STDOUT)
                if child.returncode==0:
                    if not (D/"results"/("stop-"+phase)/"metrics.json").is_file():
                        raise RuntimeError("missing completed score export "+phase)
                    break
                logs=out.read_text(errors="replace")
                if "OutOfMemoryError" not in logs and "CUDA out of memory" not in logs:
                    raise RuntimeError("evaluation error, inspect "+out.name)
                print("OOM",phase,"preserving episode files and waiting for more headroom",flush=True)
                if pair[0]==pair[1]:
                    minimum_single=min(minimum_single+3000,47500)
                else:
                    minimum_perception=min(minimum_perception+2000,41000)
                    minimum_policy=min(minimum_policy+2000,23500)
                time.sleep(60)
        print("FINISHED pilot and full",flush=True)

if __name__=="__main__":
    main()


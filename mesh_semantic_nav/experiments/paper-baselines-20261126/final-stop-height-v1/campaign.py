"""Advance to full runs only after both 12-episode pilots and their control replays pass."""
import fcntl
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from freeze import ROOT,E,freeze


def worker(args):
    stage,ds,scene,shard,count=args
    log=ROOT/'logs'/stage/ds/(scene+'-'+str(shard)+'.log')
    log.parent.mkdir(parents=True,exist_ok=True)
    command=['nice','-n','8','bash',str(E/'mp3d-objectnav-transfer-v1/stage.sh'),str(ROOT/'run.py'),
             stage,ds,scene,str(shard),str(count)]
    with log.open('a') as f:
        for _ in range(2):
            if subprocess.run(command,stdout=f,stderr=subprocess.STDOUT).returncode==0:return
        raise RuntimeError(str(log))


def main():
    spec=freeze()
    for stage in ('pilot','full'):
        jobs=[]
        for ds in ('mp3d','hssd'):
            for scene,ids in spec['tasks'][ds][stage].items():
                n=(len(ids)+49)//50
                jobs.extend((stage,ds,scene,k,n) for k in range(n))
        # Interleave datasets while keeping each loaded scene reusable for its three arms.
        a=[j for j in jobs if j[1]=='mp3d'];b=[j for j in jobs if j[1]=='hssd']
        jobs=[ls[k] for k in range(max(len(a),len(b))) for ls in (a,b) if k<len(ls)]
        with ThreadPoolExecutor(max_workers=18) as pool:
            list(pool.map(worker,jobs))
        subprocess.run(['bash',str(E/'mp3d-objectnav-transfer-v1/stage.sh'),str(ROOT/'analysis.py'),stage],check=True)
        print('PASSED',stage,flush=True)


if __name__=='__main__':
    with (ROOT/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()

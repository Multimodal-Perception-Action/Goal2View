"""Drain the initial submission and resume remaining episodes, interleaving scene libraries."""
import concurrent.futures as cf
import itertools
import os
from pathlib import Path
import signal
import time
from campaign import ROOT, E, METHODS, DATASETS, check,manifest,one
from canonical import run as canonical

def processes():
    result=[]
    for d in Path('/proc').iterdir():
        if not d.name.isdigit():continue
        try:
            if d.stat().st_uid!=os.getuid():continue
            args=(d/'cmdline').read_bytes().split(b'\0')
            wd=(d/'cwd').resolve()
        except (PermissionError,ProcessLookupError,FileNotFoundError):continue
        result.append((int(d.name),wd,args))
    return result

def handoff():
    # Old workers are separate processes, and each performs atomic per-episode writes.
    # Only terminate our exact original submission process; let all scene subprocesses exit normally.
    old=[pid for pid,cwd,args in processes() if cwd==ROOT and args[:3]==[b'python3',b'-u',b'campaign.py'] and not args[3]]
    assert len(old)<=1,old
    for pid in old:
        print('Replacing submission PID; active scene processes continue:',pid,flush=True)
        os.kill(pid,signal.SIGTERM)
    while any(os.fsencode(ROOT/'evaluate.py') in args for pid,cwd,args in processes()):
        time.sleep(4)

def main():
    assert all((ROOT/'readout'/(d+'-'+m+'-pilot.json')).is_file() for d in DATASETS for m in METHODS)
    handoff()
    groups=[list(manifest(ds)['full'].items()) for ds in DATASETS]
    # Initial long MP3D jobs and HSSD jobs start together, then naturally balance the queue.
    jobs=[]
    for batch in itertools.zip_longest(*groups,fillvalue=None):
        for d,item in zip(DATASETS,batch):
            if item is None:continue
            s,ids=item
            todo=tuple(m for m in METHODS if any(not (ROOT/'episodes'/m/d/s/(i+'.json.gz')).is_file() for i in ids))
            if todo:jobs.append(('full',d,s,todo))
    print('remaining scene jobs',len(jobs),flush=True)
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        fs={pool.submit(one,j):j for j in jobs}
        for f in cf.as_completed(fs):
            print(fs[f],f.result(),flush=True)
    for d in DATASETS:
        for m in METHODS:
            print('full',d,m,check(d,m,'full'),flush=True)
            canonical(d,m,'full')
if __name__=='__main__':main()


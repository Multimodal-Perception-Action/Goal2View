"""Run paired pilots before each method expands to both frozen test sets."""
import concurrent.futures as cf
import csv
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parent
E=ROOT.parent
METHODS=('partnr','mt_eqa','ok_robot','habitat_snap')
DATA=('hssd','mp3d')
MAN={d:json.loads((E/'known-mesh-external-v1'/('freeze-'+d+'.json')).read_bytes()) for d in DATA}
def keys(d,phase):
    return [s+'/'+i for s,ids in MAN[d][phase].items() for i in ids]
def read(m,d,k):
    with gzip.open(ROOT/'episodes'/m/d/(k+'.json.gz')) as f:
        return json.load(f)
def save(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2))
    tmp.replace(path)

def verify(m,phase):
    datasets={}
    for d in DATA:
        records=[read(m,d,k) for k in keys(d,phase)]
        assert len(records)==len(set(t['key'] for t in records))==({'hssd':1248,'mp3d':2195}[d] if phase=='full' else 12)
        moving=arrivals=0
        for k,r in zip(keys(d,phase),records):
            assert (r['key'],r['dataset'],r['method'])==(k,d,m)
            assert len(r['actions'])+1==len(r['positions']) and 1<=len(r['actions'])<=500
            assert r['success']==int(r['actions'][-1]==0 and r['final'] is not None and r['final']<.1)
            assert len(r['offers'])==len(set(t[0] for t in r['offers']))
            moving+=r['length_m']>.15
            arrivals+=r['reason']=='method_arrived'
        assert moving>0 and arrivals>0,(d,m,moving,arrivals)
        ds_spl=[r['spl'] for r in records if r['initial'] is not None and r['initial']>0 and math.isfinite(r['initial'])]
        if phase=='full':assert len(ds_spl)=={'hssd':1217,'mp3d':2195}[d]
        datasets[d]=dict(n=len(records),moving=moving,arrived=arrivals,hits=sum(r['success'] for r in records),
                         valid_spl=len(ds_spl),spl=sum(ds_spl)/len(ds_spl))
    save(ROOT/'gates'/(m+'-'+phase+'.json'),datasets)
    print(m,phase,datasets,flush=True)

def worker(m,d,phase,scene):
    dest=ROOT/'logs'/m/d
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/(scene+'-'+phase+'.log')).open('a') as log:
        subprocess.run(['bash',str(E/'mp3d-objectnav-transfer-v1/stage.sh'),str(ROOT/'run.py'),d,scene,phase,m],
                       stdout=log,stderr=log,check=True)

def lane(m):
    for phase in ('pilot','full'):
        work=[(m,d,phase,s) for d in DATA for s in MAN[d][phase]]
        with cf.ThreadPoolExecutor(max_workers={'partnr':5,'mt_eqa':6,'ok_robot':4,'habitat_snap':3}[m]) as pool:
            futures=[pool.submit(worker,*job) for job in work]
            for f in cf.as_completed(futures): f.result()
        verify(m,phase)
if __name__=='__main__':
    guard=(ROOT/'campaign.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    bad=[]
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        todo={pool.submit(lane,m):m for m in METHODS}
        for f in cf.as_completed(todo):
            try:f.result()
            except Exception as exc:
                bad.append(todo[f])
                print('FAILED',todo[f],repr(exc),flush=True)
    if bad:raise SystemExit(str(bad))
    print('COMPLETE',flush=True)

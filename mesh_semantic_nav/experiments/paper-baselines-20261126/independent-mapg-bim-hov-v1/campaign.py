"""Run each method's two predeclared pilot splits before allowing its full cohort."""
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

ROOT=Path(__file__).resolve().parent
E=ROOT.parent
DATA=('hssd','mp3d')
METHODS=('mapg','bim','hovsg')
MAN={d:json.loads((E/'known-mesh-external-v1'/('freeze-'+d+'.json')).read_bytes()) for d in DATA}


def verify(method,phase):
    totals={}
    for d in DATA:
        keys=[s+'/'+i for s,ids in MAN[d][phase].items() for i in ids]
        assert len(set(keys))==len(keys)==(12 if phase=='pilot' else {'hssd':1248,'mp3d':2195}[d])
        hits=arrivals=moving=0;spls=[]
        for k in keys:
            with gzip.open(ROOT/'episodes'/method/d/(k+'.json.gz')) as f:r=json.load(f)
            actions=r['actions'];pos=r['positions'];last=r['final'];initial=r['initial']
            assert (r['dataset'],r['method'],r['key'])==(d,method,k)
            assert len(actions)+1==len(pos) and len(actions)==len(r['yaw_before']) and 1<=len(actions)<=500 and not 0 in actions[:-1]
            assert r['success']==int(actions[-1]==0 and last is not None and last<.1)
            assert (actions[-1]==0)==(r['reason']=='method_arrived')
            length=sum(math.dist(p,q) for p,q in zip(pos,pos[1:]));assert abs(length-r['length_m'])<1.e-4
            if initial is not None and initial>0:
                assert abs(r['success']*initial/max(length,initial)-r['spl'])<1.e-4
                spls.append(r['spl'])
            hits+=r['success'];moving+=length>.15;arrivals+=actions[-1]==0
        assert moving and arrivals,(method,d,moving,arrivals)
        if phase=='full': assert len(spls)=={'hssd':1217,'mp3d':2195}[d]
        totals[d]=dict(episodes=len(keys),hits=hits,sr=hits/len(keys),spl=sum(spls)/len(spls),spl_n=len(spls),arrivals=arrivals,moving=moving)
    path=ROOT/'gates'/(method+'-'+phase+'.json');path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(totals,indent=2))
    print('PASSED',method,phase,totals,flush=True)


def run(job):
    m,d,phase,s=job
    dest=ROOT/'logs'/m/d;dest.mkdir(parents=True,exist_ok=True)
    with (dest/(s+'-'+phase+'.log')).open('a') as log:
        cmd=['nice','-n','8','bash',str(E/'mp3d-objectnav-transfer-v1/stage.sh'),str(ROOT/'run.py'),d,s,phase,m]
        subprocess.run(cmd,stdout=log,stderr=log,check=True)


def lane(m):
    for phase in ('pilot','full'):
        a=sorted(MAN['hssd'][phase]);b=sorted(MAN['mp3d'][phase])
        tasks=[]
        for i in range(max(len(a),len(b))):
            for d,scenes in zip(DATA,(a,b)):
                if i<len(scenes):tasks.append((m,d,phase,scenes[i]))
        with cf.ThreadPoolExecutor(max_workers={'mapg':5,'bim':7,'hovsg':5}[m]) as pool:
            list(pool.map(run,tasks))
        verify(m,phase)


if __name__=='__main__':
    guard=(ROOT/'campaign.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(lane,m):m for m in METHODS}
        failed=[]
        for job in cf.as_completed(jobs):
            try:job.result()
            except Exception as exc:
                print('FAILED',jobs[job],repr(exc),flush=True);failed.append(jobs[job])
    if failed:sys.exit(1)

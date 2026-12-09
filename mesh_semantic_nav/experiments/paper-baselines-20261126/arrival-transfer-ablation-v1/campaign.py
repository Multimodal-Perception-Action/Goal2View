"""Freeze both datasets; require a complete pilot before releasing full jobs."""
import csv
import fcntl
import gzip
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT=Path(__file__).resolve().parent
E=ROOT.parent
PRIOR=E/'external-full-dual-transfer-v1'
FINAL=E/'final-stop-height-v1'
FACT=E/'observability-recovery-factor-v1'
GROUPS={'score':['mapg','ok_robot','bim','partnr_shared','habitat_snap'],
        'graph':['hovsg'],'vision':['mt_eqa_224'],
        'factor':['neither','views','recovery','height_only','full_reference']}
DS=('hssd','mp3d')
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)
def freeze():
    previous=json.loads((PRIOR/'protocol.json').read_bytes())
    current=json.loads((FINAL/'protocol.json').read_bytes())
    factor=json.loads((FACT/'protocol.json').read_bytes())
    assert previous['tasks']==current['tasks']==factor['tasks']
    assert set(previous['methods'])==set(GROUPS['score']+GROUPS['graph']+GROUPS['vision'])
    for name,expected in previous['sources'].items():
        archive=E/name
        if archive==PRIOR/'worker.py': archive=PRIOR/'worker-at-freeze.py'
        assert digest(archive)==expected,name
    for name,expected in current['sources'].items():
        assert digest(FINAL/name)==expected,name
    for name,expected in factor['files'].items():
        assert digest(E/name)==expected,name
    paths=[ROOT/'worker.py',ROOT/'campaign.py',FINAL/'protocol.json',FACT/'protocol.json',PRIOR/'protocol.json']
    spec=dict(tasks=current['tasks'],sources={str(p.relative_to(E)):digest(p) for p in paths},groups=GROUPS,
              factor_flags={'neither':[False,False],'views':[True,False],'recovery':[False,True]},
              stop='arrival, no actual-pose rejection',reference='final-stop-height-v1/no_stop_check',
              matched='candidate pool, follower exposure, starts, controller and scoring frozen')
    spec['hash']=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    path=ROOT/'protocol.json'
    if path.exists():assert json.loads(path.read_bytes())==spec
    else:save(path,spec)
    return spec

def read(path):
    with gzip.open(path) as f:return json.load(f)

def table(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    tmp.replace(path)

def summarize(spec,stage):
    out=ROOT/'results';out.mkdir(exist_ok=True)
    methods=sum(GROUPS.values(),[])
    with (PRIOR/'results/full-paired.csv').open() as f:
        independent={(r['dataset'],r['episode'],r['method']):r for r in csv.DictReader(f)}
    rows=[];summary=[]
    for ds in DS:
        tasks=spec['tasks'][ds][stage]
        total=sum(map(len,tasks.values()))
        assert total==(12 if stage=='pilot' else {'hssd':1248,'mp3d':2195}[ds])
        for m in methods:
            group=[]
            for scene,ids in tasks.items():
                for i in ids:
                    key=scene+'/'+i
                    if stage=='full' and m=='full_reference':
                        r=read(FINAL/'runs/no_stop_check'/ds/(key+'.json.gz'))
                        assert r['arm']=='no_stop_check'
                        path_length=r['length']; cand=r['candidates_used']
                        inc=r['success']; sources='previous validated full arm'
                    else:
                        r=read(ROOT/'runs'/m/ds/(key+'.json.gz'))
                        assert (r['protocol'],r['key'],r['method'],r['dataset'])==(spec['hash'],key,m,ds)
                        path_length=r['length_m'];cand=r['candidates'];inc=r['prior_hit'];sources='new Habitat execution'
                    assert (r['dataset'],r['key'])==(ds,key)
                    good=r['initial'] is not None and r['initial']>0
                    baseline=independent.get((ds,key,m))
                    if baseline:assert r['digest']==baseline['candidate_sha256']
                    score=r['spl'] if good else None
                    assert not good or abs(score-r['success']*r['initial']/max(r['initial'],path_length))<1e-4
                    row=dict(dataset=ds,scene=scene,episode=i,method=m,success=r['success'],spl=score,
                             length_m=path_length,candidates=cand,old_success=inc,
                             independent_hit=int(baseline['independent_hit']) if baseline else None,
                             independent_spl=float(baseline['independent_spl']) if baseline and good else None,
                             origin=sources)
                    group.append(row)
            rows.extend(group)
            valid=[r['spl'] for r in group if r['spl'] is not None]
            if stage=='full':assert len(valid)=={'hssd':1217,'mp3d':2195}[ds]
            hits=sum(r['success'] for r in group)
            ind=[r for r in group if r['independent_hit'] is not None]
            summary.append(dict(dataset=ds,method=m,episodes=total,hits=hits,sr=100*hits/total,
                                spl_n=len(valid),spl=statistics.mean(valid),
                                independent_sr=100*statistics.mean(r['independent_hit'] for r in ind) if ind else None,
                                independent_spl=statistics.mean(r['independent_spl'] for r in ind if r['spl'] is not None) if ind else None))
    table(out/(stage+'-paired.csv'),rows);table(out/(stage+'-summary.csv'),summary)

def jobs(spec,stage):
    work=[]
    for group in GROUPS:
        for ds in DS:
            for scene,ids in spec['tasks'][ds][stage].items():
                # Reuse geometry within a building; split the longest buildings over two workers.
                n=2 if stage=='full' and len(ids)>180 and group!='vision' else 1
                for k in range(n):work.append((ds,scene,group,k,n,len(ids)/n))
    if stage=='full':
        work.sort(key=lambda job:-job[-1]*{'vision':4,'score':3,'factor':2,'graph':1}[job[2]])
    return work

def one(stage,job):
    ds,scene,group,k,n,_=job
    log=ROOT/'logs'/stage/group/ds/(scene+'-'+str(k)+'.log')
    log.parent.mkdir(parents=True,exist_ok=True)
    args=['nice','-n','10','bash',str(E/'mp3d-objectnav-transfer-v1/stage.sh'),
          str(ROOT/'worker.py'),stage,ds,scene,group,str(k),str(n)]
    cpus=sorted(os.sched_getaffinity(0))
    index=int(hashlib.sha256((ds+scene+group+str(k)).encode()).hexdigest()[:8],16)%len(cpus)
    args=['taskset','-c',','.join(str(cpus[(index+j)%len(cpus)]) for j in range(3)),*args]
    with log.open('a') as f:
        for attempt in range(2):
            rc=subprocess.call(args,stdout=f,stderr=subprocess.STDOUT)
            if rc==0:return
            time.sleep(2)
    raise RuntimeError(str(log))

def main():
    with (ROOT/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=freeze()
        for stage in ('pilot','full'):
            done=ROOT/(stage+'.done')
            if done.exists():
                assert done.read_text()==spec['hash']
                continue
            work=jobs(spec,stage)
            print('START',stage,len(work),flush=True)
            with ThreadPoolExecutor(max_workers=18 if stage=='full' else 12) as pool:
                fs=[pool.submit(one,stage,j) for j in work]
                for i,f in enumerate(as_completed(fs),1):
                    f.result();print('BUILDING GROUPS',stage,i,len(fs),flush=True)
            summarize(spec,stage)
            done.write_text(spec['hash'])
            print('COMPLETE',stage,flush=True)
if __name__=='__main__':main()


"""Freeze input/code hashes, gate both pilot cohorts, then run independent buildings."""
import csv
import fcntl
import gzip
import hashlib
import json
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
E = ROOT.parent
PRIOR = E/'instance-observability-v1'
ARMS = ['neither', 'views', 'recovery', 'both']
DATASETS = ['hssd', 'mp3d']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def freeze():
    prior = json.loads((PRIOR/'protocol.json').read_bytes())
    for name, digest in prior['sources'].items():
        assert sha(PRIOR/name) == digest, name
    files = [ROOT/'run.py',ROOT/'matched_factors.py',ROOT/'campaign.py',PRIOR/'protocol.json',
             E/'mp3d-multifloor-v1/nav3d.py',E/'visible-stop-147-independent-v1/context147.py',
             E/'mp3d-multifloor-v1/surface.py',PRIOR/'station_policy.py',PRIOR/'observability.py']
    manifest = {os.path.relpath(p, E):sha(p) for p in files}
    obj = dict(files=manifest, tasks=prior['tasks'], arms=ARMS)
    obj['sha256'] = hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
    path = ROOT/'protocol.json'
    if path.exists():
        assert json.loads(path.read_bytes()) == obj
    else:
        path.write_text(json.dumps(obj,indent=2))
    return obj

def summarize(p, stage):
    rows = []
    report = {}
    for ds in DATASETS:
        keys = [s+'/'+i for s, ids in p['tasks'][ds][stage].items() for i in ids]
        assert len(set(keys)) == len(keys) == (12 if stage=='pilot' else {'hssd':1248,'mp3d':2195}[ds])
        groups = {a:[] for a in ARMS}
        for key in keys:
            paired = [json.loads(gzip.decompress((ROOT/'runs'/a/ds/(key+'.json.gz')).read_bytes())) for a in ARMS]
            assert len({x['pool'] for x in paired}) == 1
            assert all(x['start']==paired[0]['start'] and x['initial']==paired[0]['initial'] and
                       x['category']==paired[0]['category'] and x['protocol']==p['sha256'] and
                       x['key']==key and x['arm']==a for x,a in zip(paired,ARMS))
            # Eligibility of the shadow trigger is paired up to a treatment decision.
            assert paired[0]['eligible']==paired[1]['eligible'] and paired[2]['eligible']==paired[3]['eligible']
            for a,x in zip(ARMS,paired):
                row=dict(dataset=ds,key=key,arm=a,pool=x['pool'],eligible=x['eligible'],
                         success=x['success'],spl=x['spl'],length=x['length'],reason=x['reason'])
                groups[a].append(row)
                rows.append(row)
        report[ds]={}
        for a,g in groups.items():
            valid=[r['spl'] for r in g if r['spl'] is not None]
            if stage=='full':
                assert len(valid)=={'hssd':1217,'mp3d':2195}[ds]
            hits=sum(r['success'] for r in g)
            report[ds][a]=dict(n=len(g),hits=hits,sr=100*hits/len(g),n_spl=len(valid),spl=statistics.mean(valid))
    out=ROOT/'results'
    out.mkdir(exist_ok=True)
    with (out/(stage+'-paired.csv')).open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (out/(stage+'.json')).write_text(json.dumps(report,indent=2))
    print(stage,report,flush=True)

def main():
    lock=(ROOT/'campaign.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    for stage in ['pilot','full']:
        p=freeze()
        logs=ROOT/'logs'/stage
        logs.mkdir(parents=True,exist_ok=True)
        jobs=[]
        for ds in DATASETS:
            for scene,ids in p['tasks'][ds][stage].items():
                shards = 3 if len(ids)>110 else 1
                jobs.extend((ds,scene,k,shards,len(ids)/shards) for k in range(shards))
        def work(job):
            ds,scene,k,shards,_=job
            cmd=['nice','-n','8','bash',str(E/'mp3d-objectnav-transfer-v1/stage.sh'),
                 str(ROOT/'run.py'),stage,ds,scene,str(k),str(shards)]
            with (logs/(ds+'-'+scene+'-'+str(k)+'.log')).open('a') as log:
                proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
            print(stage,ds,scene,k,proc.returncode,flush=True)
            return proc.returncode
        with ThreadPoolExecutor(max_workers=22) as pool:
            codes=list(pool.map(work, sorted(jobs,key=lambda j:-j[-1])))
        if any(codes):
            raise RuntimeError(codes)
        summarize(p,stage)

if __name__=='__main__':
    main()

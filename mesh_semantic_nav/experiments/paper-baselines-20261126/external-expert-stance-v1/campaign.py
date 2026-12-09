import concurrent.futures as cf
import csv
import gzip
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
E=ROOT.parent
METHODS=('partnr','mteqa','visibility')
DATASETS=('hssd','mp3d')
def manifest(ds):
    return json.loads((E/'known-mesh-external-v1'/('freeze-'+ds+'.json')).read_text())
def one(job):
    phase,ds,scene,methods=job
    log=ROOT/'logs'/('-'.join([phase,ds,scene,*methods])+'.log')
    with log.open('a') as out:
        return subprocess.call(['nice','-n','12','bash',str(E/'mp3d-objectnav-transfer-v1/stage.sh'),
            str(ROOT/'evaluate.py'),ds,scene,phase,*methods],stdout=out,stderr=subprocess.STDOUT)
def check(ds,method,phase):
    rows=[]
    for scene,ids in manifest(ds)[phase].items():
        for i in ids:
            fp=ROOT/'episodes'/method/ds/scene/(i+'.json.gz')
            if not fp.exists():return False
            row=json.loads(gzip.decompress(fp.read_bytes()))
            assert row['key']==scene+'/'+i and row['method']==method
            assert len(row['run']['positions'])==len(row['run']['actions'])+1
            rows.append(row)
    if phase=='pilot':
        assert len(rows)==12
        assert any(r['run']['goal'] for r in rows)
        assert any(0 in r['run']['actions'] for r in rows)
        assert any(r['run']['length_m']>0 for r in rows)
        if method=='partnr':
            counts={k:sum(r['detail'].get('ray_counts',{}).get(k,0) for r in rows) for k in ('target','occluder')}
            assert min(counts.values())>0,counts
        if method=='mteqa':
            assert any(max(r['detail'].get('scores') or [0])>0 for r in rows)
    finite=[r['run']['spl'] for r in rows if r['run']['spl'] is not None]
    report=dict(n=len(rows),candidate_has_qualified=sum(r['available'] for r in rows),selected=sum(r['selected'] for r in rows),
        hits=sum(r['run']['success'] for r in rows),spl_n=len(finite),spl=statistics.mean(finite) if finite else None,
        stops=sum(r['run']['actions'][-1]==0 for r in rows),mean_path_m=statistics.mean(r['run']['length_m'] for r in rows))
    target=ROOT/'readout'
    target.mkdir(exist_ok=True)
    with (target/('-'.join((ds,method,phase))+'.json')).open('w') as out:json.dump(report,out,indent=2)
    with (target/('-'.join((ds,method,phase))+'.csv')).open('w') as out:
        w=csv.writer(out);w.writerow(('key','instance','candidates','available','selected','success','spl','length_m','steps','reason'))
        for r in rows:
            run=r['run'];w.writerow([r['key'],r['instance'],r['candidate_count'],r['available'],r['selected'],run['success'],
                 run['spl'],run['length_m'],len(run['actions']),run['reason']])
    return True
def main():
    (ROOT/'logs').mkdir(exist_ok=True)
    files=list((ROOT/'sources').glob('*.py'))+list(ROOT.glob('*.py'))
    (ROOT/'hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
    # Separate lanes so a failed expert does not prevent validation of its counterpart.
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        pending={}
        for phase in ('pilot','full'):
            for ds in DATASETS:
                for scene in manifest(ds)[phase]:
                    for methods in (('partnr',),('mteqa','visibility')):
                        if phase=='full' and not all(all((ROOT/'readout'/('-'.join((d,m,'pilot'))+'.json')).is_file() for d in DATASETS) for m in methods):
                            continue
                        job=(phase,ds,scene,methods)
                        pending[pool.submit(one,job)]=job
            for fut in cf.as_completed(pending):
                print('job',pending[fut],fut.result(),flush=True)
            pending.clear()
            for ds in DATASETS:
                for m in METHODS:
                    try:state=check(ds,m,phase)
                    except Exception as e:state=repr(e)
                    print('gate',phase,ds,m,state,flush=True)
if __name__=='__main__':main()


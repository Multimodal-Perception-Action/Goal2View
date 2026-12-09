import concurrent.futures as cf
import csv
import gzip
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
from campaign import ROOT,E,manifest,DATASETS

def other_workers():
    n=0
    # Count our own active scene wrappers from the first campaign, plus its queued
    # jobs by checking that controller's continued existence.
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            cwd=(p/'cwd').resolve()
            args=(p/'cmdline').read_bytes().split(b'\0')
        except OSError:continue
        if cwd==ROOT and b'campaign.py' in args:n+=1
    return n

def one(item):
    ds,scene,phase=item
    out=ROOT/'logs'/('-'.join((phase,ds,scene,'mteqa224'))+'.log')
    with out.open('a') as f:
        code=subprocess.call(['nice','-n','12','bash',str(E/'mp3d-objectnav-transfer-v1/stage.sh'),
            str(ROOT/'native_run.py'),ds,scene,phase],stdout=f,stderr=subprocess.STDOUT)
    print('job',item,code,flush=True)
    return code

def score(ds,phase):
    rows=[]
    for scene,ids in manifest(ds)[phase].items():
        for i in ids:
            k=scene+'/'+i
            p=ROOT/'episodes'/'mteqa224'/ds/(k+'.json.gz')
            if not p.exists():return False
            r=json.loads(gzip.decompress(p.read_bytes()))
            assert r['key']==k
            if r['candidate_count']:assert r['detail']['pixel_size']==224
            rows.append(r)
    assert any(r['run']['length_m']>0 and r['run']['actions'][-1]==0 for r in rows)
    assert any(max(r['detail'].get('scores') or [0])>0 for r in rows)
    fin=[r['run']['spl'] for r in rows if r['run']['spl'] is not None]
    result=dict(n=len(rows),candidate_has_qualified=sum(r['available'] for r in rows),selected=sum(r['selected'] for r in rows),
                hits=sum(r['run']['success'] for r in rows),spl_n=len(fin),spl=statistics.mean(fin),
                stops=sum(r['run']['actions'][-1]==0 for r in rows),mean_path_m=statistics.mean(r['run']['length_m'] for r in rows))
    prefix=ROOT/'readout'/('-'.join((ds,'mteqa224',phase)))
    prefix.with_suffix('.json').write_text(json.dumps(result,indent=2))
    with prefix.with_suffix('.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(('key','instance','candidates','available','selected','success','spl','length_m','steps','reason'))
        for r in rows:
            t=r['run'];w.writerow([r['key'],r['instance'],r['candidate_count'],r['available'],r['selected'],t['success'],
                                    t['spl'],t['length_m'],len(t['actions']),t['reason']])
    print(phase,ds,result,flush=True)
    return True

def main():
    while other_workers():time.sleep(15)
    # Postprocess completed earlier arms, even if a native-resolution case later fails.
    subprocess.call(['python3',str(ROOT/'paired.py'),'full'])
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        for phase in ('pilot','full'):
            jobs=[(d,s,phase) for d in DATASETS for s in manifest(d)[phase]]
            result=list(ex.map(one,jobs))
            passed=[score(d,phase) for d in DATASETS]
            if any(result) or not all(passed):return
    from paired import compare
    for d in DATASETS:
        for b in ('mteqa','partnr','visibility'):
            tag=d+'-mteqa224-'+b+'-full'
            compare(ROOT/'readout'/(d+'-mteqa224-full.csv'),ROOT/'readout'/(d+'-'+b+'-full.csv'),tag)

if __name__=='__main__':main()


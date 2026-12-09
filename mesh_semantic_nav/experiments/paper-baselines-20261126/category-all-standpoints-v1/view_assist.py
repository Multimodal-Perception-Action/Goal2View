"""Independent pilot equivalence check followed by disjoint, locked building workers."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import itertools
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
DATA=('hssd','mp3d')

def jobs(phase):
    groups=[]
    for ds in DATA:
        manifest=json.loads((HERE.parent/'known-mesh-external-v1'/('freeze-'+ds+'.json')).read_bytes())
        groups.append([(ds,s,ids) for s,ids in manifest[phase].items() if ids])
    return groups

def call(lane,ds,scene,phase):
    path=HERE/'view'/'logs'/('aux-'+phase+'-'+ds+'-'+scene+'.log')
    with path.open('a') as log:
        subprocess.run(['bash',str(HERE.parent/'mp3d-objectnav-transfer-v1/stage.sh'),str(HERE/'episode.py'),
                     lane,ds,scene,phase],stdout=log,stderr=log,check=True)

def pilots(job):
    ds,scene,ids=job
    call('verify',ds,scene,'pilot')
    checked=0
    for i in ids:
        suffix=Path('episodes')/ds/scene/(i+'.json.gz')
        with gzip.open(HERE/'verify'/suffix) as g: new=json.load(g)
        assert new['key']==scene+'/'+i
        if (HERE/'view'/suffix).exists():
            with gzip.open(HERE/'view'/suffix) as g: old=json.load(g)
            assert new==old,(ds,scene,i,'accelerated pilot differs')
            checked+=1
    print('verified',ds,scene,len(ids),checked,flush=True)
    return checked

if __name__=='__main__':
    assert len(list((HERE/'iou-checks').glob('*.json')))==2
    with ThreadPoolExecutor(max_workers=4) as pool:
        checks=list(pool.map(pilots,itertools.chain(*jobs('pilot'))))
    assert sum(checks)>0
    (HERE/'verify'/'pilot-passed.json').write_text(json.dumps(dict(hssd=12,mp3d=12,overlap=sum(checks))))
    later=[list(reversed(g))[:n] for g,n in zip(jobs('full'),(23,6))]
    q=[j for pair in itertools.zip_longest(*later) for j in pair if j]
    def one(j):
        call('view',j[0],j[1],'full')
        print('full',j[0],j[1],flush=True)
    with ThreadPoolExecutor(max_workers=9) as pool:list(pool.map(one,q))

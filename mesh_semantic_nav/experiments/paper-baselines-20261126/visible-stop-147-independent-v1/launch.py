import os,json,sys,subprocess,concurrent.futures
from pathlib import Path
from collections import Counter
r=Path(__file__).resolve().parent
f=json.loads((r/'freeze.json').read_bytes())
phase=sys.argv[1]; logs=r/'logs'/phase;logs.mkdir(parents=True,exist_ok=True)
if phase=='audit':jobs=[('mp3d',s) for s,n in Counter(k.split('/')[0] for k in f['diagnose']).most_common()]
else:jobs=sorted([(d,s) for d,ks in f[phase].items() for s in set(k.split('/')[0] for k in ks)],key=lambda j:-sum(k.startswith(j[1]+'/') for k in f[phase][j[0]]))
def work(job):
    ds,sc=job
    args=[r/'audit147.py',sc] if phase=='audit' else [r/'eval147.py',phase,ds,sc]
    with (logs/(sc+'.log')).open('a') as out:
        p=subprocess.run(['nice','-n','7','bash',r.parent/'mp3d-objectnav-transfer-v1/stage.sh',*args],stdout=out,stderr=subprocess.STDOUT)
    print(ds,sc,p.returncode,flush=True);return p.returncode
with concurrent.futures.ThreadPoolExecutor(max_workers=int(os.environ.get('NAV_JOBS','14'))) as pool:
    codes=list(pool.map(work,jobs))
sys.exit(int(any(codes)))

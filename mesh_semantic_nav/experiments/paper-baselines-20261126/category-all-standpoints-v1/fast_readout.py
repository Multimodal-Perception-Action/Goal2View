"""Report the first five completed policies while full-resolution views are evaluated."""
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
from pathlib import Path
import statistics
import time
from report import DATA,HERE,METHODS,csvfile

def read(path):
    with gzip.open(path) as f:r=json.load(f)
    return r['initial'],{m:(t['success'],t['spl']) for m,t in r['methods'].items()}
while not (HERE/'fast/full-passed.json').is_file():
    time.sleep(8)
rows=[]
for d in DATA:
    manifest=json.loads((HERE.parent/'known-mesh-external-v1'/('freeze-'+d+'.json')).read_bytes())
    paths=[HERE/'fast/episodes'/d/s/(i+'.json.gz') for s,ids in manifest['full'].items() for i in ids]
    with ThreadPoolExecutor(max_workers=10) as pool:stats=list(pool.map(read,paths))
    for m in stats[0][1]:
        n=len(stats); hit=sum(v[m][0] for _,v in stats)
        spl=[v[m][1] for init,v in stats if init is not None and init>0]
        rows.append(dict(ds=d,method=m,n=n,success=hit,sr=hit/n,spl_n=len(spl),spl=statistics.mean(spl)))
out=HERE/'results'
out.mkdir(exist_ok=True)
csvfile(out/'fast-audited.csv',rows)
print(json.dumps(rows),flush=True)

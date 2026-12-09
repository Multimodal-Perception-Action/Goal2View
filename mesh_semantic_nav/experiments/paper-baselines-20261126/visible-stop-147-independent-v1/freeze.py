"""Freeze paired cohorts before examining candidate and route diagnostics."""
import csv,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
E=ROOT.parent
def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
a=E/'independent-category-nav-v1/results/episodes.csv'
b=E/'independent-mapg-bim-hov-v1/results/episodes.csv'
us={(r['dataset'],r['episode']):r for r in read(a) if r['method']=='ours'}
mp={(r['dataset'],r['key']):r for r in read(b) if r['method']=='mapg'}
assert us.keys()==mp.keys()
out={'diagnose':[],'protected':[],'pilot':{},'full':{},'source_sha256':{p.name+str(i):hashlib.sha256(p.read_bytes()).hexdigest() for i,p in enumerate((a,b))}}
for (ds,k),u in us.items():
    m=mp[ds,k];assert u['category']==m['category']
    if ds=='mp3d':
        if m['success']=='1' and u['success']=='0' and u['reason']=='confirmed_visible_region':out['diagnose'].append(k)
        if m['success']=='0' and u['success']=='1':out['protected'].append(k)
for ds in ['hssd','mp3d']:
    old=json.loads((E/'known-mesh-external-v1'/('freeze-'+ds+'.json')).read_bytes())
    keys=lambda phase:sorted(s+'/'+i for s,ids in old[phase].items() for i in ids)
    out['full'][ds]=keys('full')
    assert set(keys('full'))=={k for d,k in us if d==ds}
    out['pilot'][ds]=keys('pilot')
# Include predeclared failure and protection probes along with the original smoke cohort.
rank=lambda s:hashlib.sha256(('stop-audit-147/'+s).encode()).hexdigest()
for name in ('diagnose','protected'):
    out[name]=sorted(out[name])
    out['pilot']['mp3d']+=sorted(out[name],key=rank)[:12]
out['pilot']['mp3d']=sorted(set(out['pilot']['mp3d']))
assert len(out['diagnose'])==147 and len(out['protected'])==172
p=ROOT/'freeze.json';raw=json.dumps(out,sort_keys=True,indent=2).encode()
if p.exists():assert p.read_bytes()==raw
else:p.write_bytes(raw)
print(len(out['diagnose']),len(out['protected']),{d:len(x) for d,x in out['pilot'].items()})

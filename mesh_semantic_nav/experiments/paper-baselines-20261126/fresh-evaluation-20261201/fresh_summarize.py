import json,gzip,csv,statistics,math,hashlib,itertools
from pathlib import Path
ROOT=Path(__file__).resolve().parent
m=json.loads((ROOT/'fresh-frozen.json').read_text());expected={(s,i) for s,ids in m['tasks'].items() for i in ids}
frozen_hash=hashlib.sha256((ROOT/'fresh-frozen.json').read_bytes()).hexdigest()
source_hashes=json.loads((ROOT/'method-sha256.json').read_text())
for rel,digest in source_hashes.items():assert hashlib.sha256((ROOT/'frozen-method'/Path(rel).name).read_bytes()).hexdigest()==digest
records=[]
for p in (ROOT/'runs').glob('*/*.json.gz'):
 r=json.loads(gzip.decompress(p.read_bytes()))
 assert r['manifest_sha256']==frozen_hash
 assert (r['scene'],r['episode']) in expected
 assert len(r['actions'])+1==len(r['positions'])
 length=sum(math.dist(a,b) for a,b in zip(r['positions'],r['positions'][1:]))
 assert abs(length-r['length'])<1e-7
 assert r['success']==int(r['actions'][-1]=='stop' and r['final'] is not None and r['final']<.1)
 if r['spl'] is not None:assert abs(r['spl']-r['success']*r['initial']/max(r['initial'],length))<1e-4
 records.append(r)
assert len(records)==len(set((r['scene'],r['episode']) for r in records))
missing=sorted(expected-{(r['scene'],r['episode']) for r in records})
def summarize(rs):
 valid=[r['spl'] for r in rs if r['spl'] is not None]
 return {'n':len(rs),'success':sum(r['success'] for r in rs),'sr_pct':100*statistics.mean(r['success'] for r in rs) if rs else None,'spl_n':len(valid),'spl':statistics.mean(valid) if valid else None}
out={'status':'complete' if not missing else 'partial','manifest_sha256':hashlib.sha256((ROOT/'fresh-frozen.json').read_bytes()).hexdigest(),'missing':missing,'all':summarize(records),'buildings':{s:summarize([r for r in records if r['scene']==s]) for s in m['selected']},'scope':m['scope'],'control_replay':json.loads((ROOT/'control-replay-passed.json').read_text())}
out['categories']={c:summarize([r for r in records if r['category']==c]) for c in sorted({r['category'] for r in records})}
if not missing:
 blocks=list(out['buildings'].values()); vals=[]
 for draw in itertools.product(range(len(blocks)),repeat=len(blocks)):
  b=[blocks[i] for i in draw]; vals.append((100*sum(x['success'] for x in b)/sum(x['n'] for x in b),sum(x['spl']*x['spl_n'] for x in b)/sum(x['spl_n'] for x in b)))
 for i,name in enumerate(['sr_pct','spl']):
  v=sorted(x[i] for x in vals);out[name+'_building_bootstrap95']=[v[int(.025*len(v))],v[min(len(v)-1,int(.975*len(v)))]]
out['note']='Building-cluster intervals are descriptive with only five sampled buildings. Current method is frozen no_stop_check. No parameter tuning based on these results.'
(ROOT/'fresh-results.json').write_text(json.dumps(out,indent=2))
with (ROOT/'fresh-episodes.csv').open('w') as f:
 fields=['scene','episode','category','success','spl','initial','final','length','reason','seconds'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in records)
print(json.dumps(out,indent=2))

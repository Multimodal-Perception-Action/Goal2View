"""Early verification of an entirely finished native method/dataset cohort."""
import gzip,hashlib,json,math,statistics,sys
from pathlib import Path

root=Path(__file__).resolve().parent
dataset,method=sys.argv[1:]
raw=(root/'full-manifest.json').read_bytes();manifest=json.loads(raw)
manifest_hash=hashlib.sha256(raw).hexdigest()
protocol=json.loads((root/'frozen-native-protocol.json').read_text())['methods'][method]
protocol_hash=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
expected={(s,i) for s,ids in manifest['tasks'][dataset].items() for i in ids}
paths=list((root/'results'/method/dataset).glob('*/*.json.gz'))
assert {(p.parent.name,p.name[:-8]) for p in paths}==expected,'Cohort is not complete'
rows=[]
for path in paths:
    r=json.loads(gzip.decompress(path.read_bytes()))
    assert (r['dataset'],r['method'],r['scene'],r['episode'])==(dataset,method,path.parent.name,path.name[:-8])
    ref=manifest['references'][dataset+'/'+r['scene']+'/'+r['episode']]
    assert r['manifest_sha256']==manifest_hash and r['method_protocol_sha256']==protocol_hash
    assert r['category']==ref['category'] and math.dist(r['positions'][0],ref['start'])<1e-5
    assert r['initial']==ref['initial'] or (r['initial'] is not None and ref['initial'] is not None and abs(r['initial']-ref['initial'])<1e-4)
    assert 0<len(r['actions'])<=500 and len(r['actions'])+1==len(r['positions'])
    length=sum(math.dist(a,b) for a,b in zip(r['positions'],r['positions'][1:]))
    assert abs(length-r['length_m'])<1e-4
    assert r['success']==int(r['actions'][-1]==0 and r['final'] is not None and r['final']<.1)
    if r['initial'] is not None:assert abs(r['spl']-r['success']*r['initial']/max(r['initial'],length))<1e-4
    else:assert r['spl'] is None
    rows.append(r)
valid=[r['spl'] for r in rows if r['spl'] is not None]
assert len(rows)==(1248 if dataset=='hssd' else 2195)
assert len(valid)==(1217 if dataset=='hssd' else 2195)
result=dict(status='passed',dataset=dataset,method=method,n=len(rows),success=sum(r['success'] for r in rows),
            sr_pct=100*statistics.mean(r['success'] for r in rows),spl_n=len(valid),spl=statistics.mean(valid),
            scope='Complete single cohort only; the all-cohort audit remains mandatory before publication.')
(root/('completed-cohort-'+dataset+'-'+method+'.json')).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))

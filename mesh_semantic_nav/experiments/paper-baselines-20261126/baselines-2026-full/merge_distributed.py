"""Import only the assigned 105 records, then release the existing full audit."""
import fcntl,gzip,hashlib,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SHARED=Path('/storage/users/zejian/dualstance-review-20261201-105');COORD=SHARED/'coordination'
guard=(ROOT/'merge-distributed.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
plan=json.loads((COORD/'distributed-plan.json').read_text())
allowed={(j['method'],j['dataset'],j['scene'],i) for j in plan['hosts']['105']['jobs'] for i in j['ids']}
manifest_hash=hashlib.sha256((ROOT/'full-manifest.json').read_bytes()).hexdigest()
protocol=json.loads((ROOT/'frozen-native-protocol.json').read_text())
protocol_hashes={m:hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest() for m,v in protocol['methods'].items()}
journal=ROOT/'execution-host-105.jsonl';seen={}
if journal.exists():
    for line in journal.read_text().splitlines():
        r=json.loads(line);seen[tuple(r['key'])]=r['sha256']
while True:
    added=0
    for p in (SHARED/'results').glob('*/*/*/*.json.gz'):
        key=tuple(p.relative_to(SHARED/'results').parts[:3])+(p.name[:-8],)
        assert key in allowed,('Unassigned result',key)
        if key in seen:continue
        payload=p.read_bytes();digest=hashlib.sha256(payload).hexdigest();r=json.loads(gzip.decompress(payload))
        assert tuple(r[k] for k in ['method','dataset','scene','episode'])==key
        assert r['manifest_sha256']==manifest_hash and r['method_protocol_sha256']==protocol_hashes[key[0]]
        dest=ROOT/'results'/p.relative_to(SHARED/'results');dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():assert hashlib.sha256(dest.read_bytes()).hexdigest()==digest,('Conflicting duplicate',key)
        else:
            tmp=dest.with_suffix('.105-import.tmp');tmp.write_bytes(payload);tmp.replace(dest)
        with journal.open('a') as f:f.write(json.dumps(dict(key=key,host='105',sha256=digest))+'\n')
        seen[key]=digest;added+=1
    statuses={}
    for host in ['105','106']:
        p=COORD/('distributed-status-'+host+'.json')
        if p.exists():statuses[host]=json.loads(p.read_text())
    if added:print('IMPORTED',added,'TOTAL_105',len(seen),flush=True)
    if any(s['status']=='failed' for s in statuses.values()):
        (ROOT/'distributed-failures.json').write_text(json.dumps(statuses,indent=2))
        print('HOST_FAILURE_REQUIRES_ATTENTION',flush=True)
    if len(statuses)==2 and all(s['status']=='complete' for s in statuses.values()):
        assert set(seen)==allowed and len(list((ROOT/'results').glob('*/*/*/*.json.gz')))==6886
        for p in COORD.glob('*.json'):(ROOT/p.name).write_bytes(p.read_bytes())
        for name in ['cross-host-control-audit.json','staging-audit.json']:(ROOT/('105-'+name)).write_bytes((SHARED/name).read_bytes())
        if (SHARED/'resource-adjustment-105.json').exists():
            (ROOT/'105-resource-adjustment.json').write_bytes((SHARED/'resource-adjustment-105.json').read_bytes())
        (ROOT/'campaign-status.json').write_text(json.dumps(dict(status='complete',failures=[],distributed_hosts=['106','105'],new_executions=6886),indent=2))
        print('DISTRIBUTED_FULL_CAMPAIGN_COMPLETE',flush=True);break
    time.sleep(20)

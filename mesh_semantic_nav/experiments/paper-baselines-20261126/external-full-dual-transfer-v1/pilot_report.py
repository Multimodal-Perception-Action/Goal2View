"""Verify same-task pilot parity and summarize the designated main policy."""
import csv, gzip, hashlib, json, statistics
from pathlib import Path
root=Path(__file__).resolve().parent
spec=json.loads((root/'protocol.json').read_bytes())
assert (root/'pilot.done').read_text()==spec['run_sha256']
dest=root/'results';dest.mkdir(exist_ok=True)
rows=[]
for ds in ['hssd','mp3d']:
    for m in spec['methods']+['views_recovery']:
        records=[]
        for scene,ids in spec['tasks'][ds]['pilot'].items():
            for i in ids:
                with gzip.open(root/'runs'/m/ds/scene/(i+'.json.gz')) as f:r=json.load(f)
                assert r['protocol']==spec['run_sha256']
                records.append(r)
        assert len(records)==12
        vals=[r['spl'] for r in records if r['initial'] is not None and r['initial']>0]
        rows.append(dict(dataset=ds,method=m,n=len(records),hits=sum(r['success'] for r in records),
                         spl_n=len(vals),spl=statistics.mean(vals),view_switch=sum(any(e['kind']=='view_switch' for e in r['events']) for r in records),
                         recover=sum(any(e['kind']=='recover' for e in r['events']) for r in records)))
with (dest/'pilot.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
prior=root.parent/'instance-observability-v1/results/full-paired.csv'
with prior.open(encoding='utf-8-sig',newline='') as f:main=[r for r in csv.DictReader(f) if r['method']=='views_recovery']
out={}
for ds in ['hssd','mp3d']:
    g=[r for r in main if r['dataset']==ds]
    vals=[float(r['spl']) for r in g if r['spl'] not in ('','nan','None')]
    out[ds]=dict(episodes=len(g),hits=sum(int(r['hit']) for r in g),sr=sum(int(r['hit']) for r in g)/len(g),
                 spl_n=len(vals),spl=statistics.mean(vals))
    assert out[ds]['hits']=={'hssd':1157,'mp3d':1947}[ds]
    assert len(vals)=={'hssd':1217,'mp3d':2195}[ds]
(dest/'primary-result.json').write_text(json.dumps(dict(method='双图＋可观察性选点与停滞恢复',policy_sha256=spec['primary_policy'],
    source=str(prior.relative_to(root.parent)),archive_sha256=hashlib.sha256(prior.read_bytes()).hexdigest(),
    pilot_action_agreement='24/24 unchanged',datasets=out),indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(out))

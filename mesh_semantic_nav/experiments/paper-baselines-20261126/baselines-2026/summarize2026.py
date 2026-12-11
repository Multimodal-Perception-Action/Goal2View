"""Audit all per-task trajectories and compare against the existing frozen cohort."""
import csv,gzip,hashlib,json,math,statistics,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
FRESH=ROOT.parent/'fresh-evaluation-20261201'
manifest_bytes=(FRESH/'fresh-frozen.json').read_bytes()
manifest=json.loads(manifest_bytes)
manifest_hash=hashlib.sha256(manifest_bytes).hexdigest()
expected={(s,str(i)) for s,ids in manifest['tasks'].items() for i in ids}
assert len(expected)==135
protocol=json.loads((ROOT/'frozen-native-protocol.json').read_text())
protocol_hashes={m:hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest() for m,p in protocol['methods'].items()}
methods=['dualstance','mapg','partnr','mt_eqa','ok_robot','hovsg','bim','ovsegdt_gt_mask','threediff_mesh_stop']
records={};missing={};rows=[]
for method in methods:
    directory=FRESH/'runs' if method=='dualstance' else ROOT/'results'/method if method in protocol_hashes else FRESH/'baselines/episodes'/method
    paths={ (p.parent.name,p.name.removesuffix('.json.gz')):p for p in directory.glob('*/*.json.gz') }
    assert not (set(paths)-expected),(method,'unexpected tasks',set(paths)-expected)
    missing[method]=len(expected-set(paths))
    records[method]={}
    for key in sorted(paths):
        r=json.loads(gzip.decompress(paths[key].read_bytes()))
        assert (r['scene'],str(r['episode']))==key and r['manifest_sha256']==manifest_hash
        assert r['initial']>0 and math.isfinite(r['initial'])
        a=r['actions'];p=r['positions']
        assert 0<len(a)<=500 and len(p)==len(a)+1
        length=sum(math.dist(x,y) for x,y in zip(p,p[1:]))
        assert abs(length-r.get('length',r.get('length_m')))<1e-5
        assert r['success']==int(a[-1] in (0,'stop') and r['final'] is not None and r['final']<.1)
        assert abs(r['spl']-r['success']*r['initial']/max(r['initial'],length))<1e-4
        if method!='dualstance':
            ref=records['dualstance'][key]
            assert r['category']==ref['category'] and math.dist(p[0],ref['positions'][0])<1e-5
            assert abs(r['initial']-ref['initial'])<1e-5
        if method in protocol_hashes:
            assert r['method_protocol_sha256']==protocol_hashes[method]
            for step_index,(action,x,y) in enumerate(zip(a,p,p[1:])):
                displacement=math.dist(x,y)
                horizontal=math.hypot(x[0]-y[0],x[2]-y[2])
                # The first simulator action snaps some dataset starts onto the
                # NavMesh (independently replayed). Subsequent turns do not move.
                if step_index:
                    assert horizontal<.27,('nonphysical horizontal displacement',method,key,horizontal)
                    if action!=1:assert horizontal<1e-4,('horizontal motion during a turn/stop',method,key)
        records[method][key]=r
        rows.append(dict(method=method,scene=key[0],episode=key[1],category=r['category'],success=r['success'],spl=r['spl'],length_m=length,actions=len(a),initial=r['initial'],final=r['final']))
def stats(rs):
    rs=list(rs)
    return dict(n=len(rs),success=sum(r['success'] for r in rs),sr_pct=100*statistics.mean(r['success'] for r in rs) if rs else None,spl=statistics.mean(r['spl'] for r in rs) if rs else None)
summary=dict(status='complete' if not any(missing.values()) else 'partial',manifest_sha256=manifest_hash,
             missing=missing,methods={m:stats(r.values()) for m,r in records.items()},
             buildings={m:{s:stats(r for (scene,i),r in records[m].items() if scene==s) for s in manifest['tasks']} for m in methods},
             excluded_methods=['Habitat Snap'],
             scope='Five project-held-out HSSD buildings, 135 frozen tasks, selected after auditing recorded development exposure; not an official test split and not proof of absence of undocumented human exposure.',
             new_methods_note='Transferred released 2026 policies, not original-dataset reproductions. OVSegDT uses annotated-mesh GT target masks; ThreeDiff uses NavMesh floorplans and mesh-based STOP with no oracle fallback. See frozen-native-protocol.json for all changes.')
categories=sorted({r['category'] for r in records['dualstance'].values()})
summary['categories']={m:{c:stats(r for r in records[m].values() if r['category']==c) for c in categories} for m in methods}
summary['paired_vs_dualstance']={}
for m in methods[1:]:
    if missing[m]:continue
    pairs=[(records['dualstance'][key],records[m][key]) for key in sorted(expected)]
    summary['paired_vs_dualstance'][m]={
        'both_success':sum(bool(a['success'] and b['success']) for a,b in pairs),
        'dualstance_only':sum(bool(a['success'] and not b['success']) for a,b in pairs),
        'baseline_only':sum(bool(b['success'] and not a['success']) for a,b in pairs),
        'both_failure':sum(bool(not a['success'] and not b['success']) for a,b in pairs)}
summary['new_methods_termination']={m:{
    'success':sum(r['success'] for r in records[m].values()),
    'unsuccessful_stop':sum(not r['success'] and r['actions'][-1]==0 for r in records[m].values()),
    'step_limit':sum(r['actions'][-1]!=0 for r in records[m].values())}
    for m in protocol_hashes}
out=ROOT/'comparison';out.mkdir(exist_ok=True)
(out/'results.json').write_text(json.dumps(summary,indent=2))
with (out/'episodes.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with (out/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['method','n','success','sr_pct','spl']);w.writeheader();w.writerows(dict(method=m,**s) for m,s in summary['methods'].items())
print(json.dumps({k:summary[k] for k in ['status','missing','methods']},indent=2),flush=True)
if summary['status']=='complete':
    checked={}
    for spec in protocol['methods'].values():
        for filename,expected_hash in spec['file_sha256'].items():
            if filename not in checked:checked[filename]=hashlib.sha256(Path(filename).read_bytes()).hexdigest()
            assert checked[filename]==expected_hash,('source changed after freezing',filename)
    lines=['Same 5 HSSD buildings / 135 frozen episodes. Habitat Snap excluded.','method | successes/tasks | SR (%) | SPL']
    for m,s in summary['methods'].items():lines.append(f"{m} | {s['success']}/{s['n']} | {s['sr_pct']:.2f} | {s['spl']:.4f}")
    lines+=['',summary['scope'],summary['new_methods_note']]
    (out/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    with tarfile.open(ROOT/'results-2026-audited.tar.gz','w:gz') as archive:
        for folder in ['comparison','results','controls','audits']:
            for p in (ROOT/folder).rglob('*'):
                if p.is_file():archive.add(p,arcname=str(p.relative_to(ROOT)))
        for p in ROOT.glob('*.py'):archive.add(p,arcname=p.name)
        archive.add(ROOT/'frozen-native-protocol.json',arcname='frozen-native-protocol.json')
        archive.add(FRESH/'fresh-frozen.json',arcname='fresh-frozen.json')
    print('AUDITED_ARCHIVE_READY',flush=True)

"""Audit complete frozen cohorts and derive all paper-facing metrics from records."""
import csv,gzip,hashlib,io,json,math,statistics,sys,tarfile
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
E=Path('/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126')
raw=(ROOT/'full-manifest.json').read_bytes();manifest=json.loads(raw)
manifest_hash=hashlib.sha256(raw).hexdigest()
protocol=json.loads((ROOT/'frozen-native-protocol.json').read_text())
native=list(protocol['methods'])
expected={d:{(s,i) for s,ids in scenes.items() for i in ids} for d,scenes in manifest['tasks'].items()}
missing={m:{d:len(expected[d]-{(p.parent.name,p.name[:-8]) for p in (ROOT/'results'/m/d).glob('*/*.json.gz')}) for d in expected} for m in native}
print('MISSING',json.dumps(missing),flush=True)
originals_only='--originals' in sys.argv
if not originals_only and any(n for row in missing.values() for n in row.values()):
    raise SystemExit('Full summaries require all 6,886 new records; no missing task is scored as a failure.')

canonical_methods=['bim','hovsg','ok_robot','mt_eqa','partnr','mapg','ovsegdt_gt_mask','threediff_mesh_stop','dualstance']
methods=[m for m in canonical_methods if m not in native] if originals_only else native
old_hits={'hssd':[226,835,882,947,1015,1019,1159],'mp3d':[573,1421,1598,1763,1841,1940,1947]}
old_spl={'hssd':[.1276,.4208,.4940,.4070,.5646,.4204,.7040],'mp3d':[.1589,.4391,.5320,.4088,.6192,.4295,.7055]}
protocol_hashes={m:hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest() for m,p in protocol['methods'].items()}
records={};rows=[];counts=Counter()
motion_seen=set()
if not originals_only:
    motion_raw=(ROOT/'native-motion-replay-audit.json').read_bytes();motion=json.loads(motion_raw)
    flags_raw=(ROOT/'native-motion-flags.json').read_bytes();flags=json.loads(flags_raw)
    assert motion['status']=='passed' and motion['scanned_records']==6886
    assert motion['flags_sha256']==hashlib.sha256(flags_raw).hexdigest()
    motion_index={tuple(a['key']):a for a in motion['records']}
    flag_index={tuple(f[k] for k in ['method','dataset','scene','episode']):f for f in flags['flags']}
    assert len(motion_index)==motion['flagged_records']==flags['flagged_records']
    assert set(motion_index)==set(flag_index)

def stats(rs):
    rs=list(rs);valid=[r['spl'] for r in rs if r['spl'] is not None]
    return dict(n=len(rs),success=sum(r['success'] for r in rs),sr_pct=100*statistics.mean(r['success'] for r in rs),
                spl_n=len(valid),spl=statistics.mean(valid) if valid else None)

def locate(method,d,s,i):
    if method in native:return ROOT/'results'/method/d/s/(i+'.json.gz')
    if method=='dualstance':return E/'final-stop-height-v1/runs/no_stop_check'/d/s/(i+'.json.gz')
    group='independent-mapg-bim-hov-v1' if method in ['bim','hovsg','mapg'] else 'independent-category-nav-v1'
    return E/group/'episodes'/method/d/s/(i+'.json.gz')

for d in expected:
    records[d]={}
    for method in methods:
        records[d][method]={}
        if method in native:
            observed={(p.parent.name,p.name[:-8]) for p in (ROOT/'results'/method/d).glob('*/*.json.gz')}
            assert observed==expected[d],(method,d,'unexpected tasks',observed-expected[d])
        for s,i in sorted(expected[d]):
            path=locate(method,d,s,i);payload=path.read_bytes();r=json.loads(gzip.decompress(payload))
            ref=manifest['references'][d+'/'+s+'/'+i]
            assert r['category']==ref['category'] and math.dist(r['positions'][0],ref['start'])<1e-5
            assert r['initial']==ref['initial'] or (r['initial'] is not None and ref['initial'] is not None and abs(r['initial']-ref['initial'])<1e-4)
            if method=='partnr':assert hashlib.sha256(payload).hexdigest()==ref['reference_sha256']
            actions=r['actions'];positions=np.asarray(r['positions'],dtype=float)
            assert 0<len(actions)<=500 and positions.shape==(len(actions)+1,3) and np.isfinite(positions).all()
            length=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
            assert abs(length-r.get('length_m',r.get('length')))<1e-4,(method,d,s,i,'length')
            stop=actions[-1] in (0,'stop','STOP')
            assert r['success']==int(stop and r['final'] is not None and r['final']<.1),(method,d,s,i,'success')
            valid=r['initial'] is not None and math.isfinite(r['initial']) and r['initial']>0
            if valid:assert abs(r['spl']-r['success']*r['initial']/max(r['initial'],length))<1e-4,(method,d,s,i,'spl')
            else:assert r['spl'] is None,(method,d,s,i,'invalid SPL')
            if method in native:
                assert r['manifest_sha256']==manifest_hash and r['method_protocol_sha256']==protocol_hashes[method]
                assert (r['dataset'],r['scene'],r['episode'],r['method'])==(d,s,i,method)
                displacement=np.linalg.norm(np.diff(positions,axis=0)[:,[0,2]],axis=1)
                flagged={j for j,(a,dist) in enumerate(zip(actions,displacement)) if j>0 and (dist>=.27 or (a!=1 and dist>=1e-4))}
                if flagged:
                    key=(method,d,s,i);evidence=motion_index[key];flag=flag_index[key];motion_seen.add(key)
                    assert {e['step'] for e in flag['events']}==flagged
                    assert evidence['status']=='passed' and evidence['trace_sha256']==flag['trace_sha256']==hashlib.sha256(payload).hexdigest()
                    replay_raw=(ROOT/'motion-replays'/method/d/s/(i+'.json.gz')).read_bytes()
                    assert hashlib.sha256(replay_raw).hexdigest()==evidence['replay_sha256']
                    replay=json.loads(gzip.decompress(replay_raw))
                    assert replay['actions']==actions and np.max(np.linalg.norm(np.asarray(replay['positions'])-positions,axis=1))<1e-5
                    for field in ['success','spl','final','final_pose','sensor_poses']:assert replay[field]==r[field]
                    assert {e['step'] for e in replay['filter_events']}==flagged
                    for event in replay['filter_events']:
                        j=event['step']
                        assert math.dist(event['start'],event['unfiltered_end'])<1e-5
                        assert math.dist(event['start'],positions[j])<1e-5 and math.dist(event['filtered_end'],positions[j+1])<1e-5
                assert math.dist(r['final_pose']['position'],positions[-1])<1e-5
            row=dict(dataset=d,method=method,scene=s,episode=i,category=r['category'],success=r['success'],
                     spl=r['spl'],initial=r['initial'],final=r['final'],length_m=length,actions=len(actions),
                     termination='success' if r['success'] else 'unsuccessful_stop' if stop else 'step_limit',
                     trace_sha256=hashlib.sha256(payload).hexdigest(),protocol_sha256=r.get('method_protocol_sha256',r.get('protocol','')))
            rows.append(row);records[d][method][s,i]=row;counts[method,d]+=1
        stat=stats(records[d][method].values())
        assert stat['n']==(1248 if d=='hssd' else 2195) and stat['spl_n']==(1217 if d=='hssd' else 2195)
        if method not in native:
            index=[m for m in methods if m not in native].index(method)
            assert stat['success']==old_hits[d][index] and abs(stat['spl']-old_spl[d][index])<=.00005001,(method,d,stat)
        print('AUDITED',d,method,json.dumps(stat),flush=True)

if originals_only:
    audit=dict(status='passed',scope='Original seven policies only; new campaign remains pending.',
               methods={d:{m:stats(rs.values()) for m,rs in records[d].items()} for d in records},records=len(rows))
    (ROOT/'original-cohorts-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    raise SystemExit(0)

assert motion_seen==set(motion_index),'Every flagged trajectory must have matching replay evidence'

# Reuse the completed 24,101-trajectory audit; do not reread all network-disk
# trajectories merely to obtain the already-published per-task score cache.
original_audit_raw=(ROOT/'original-cohorts-audit.json').read_bytes()
original_audit=json.loads(original_audit_raw)
assert original_audit['status']=='passed' and original_audit['records']==7*(1248+2195)
cache_path=E/'arrival-transfer-ablation-v1/results/full-paired.csv'
cache_bytes=cache_path.read_bytes();cache_hash=hashlib.sha256(cache_bytes).hexdigest()
cached=list(csv.DictReader(io.StringIO(cache_bytes.decode())))
original_rows=[]
for d in expected:
    for m in [m for m in canonical_methods if m not in native]:
        source_method={'dualstance':'full_reference','partnr':'partnr_shared','mt_eqa':'mt_eqa_224'}.get(m,m)
        success_key,spl_key=('success','spl') if m=='dualstance' else ('independent_hit','independent_spl')
        records[d][m]={}
        for row in cached:
            if row['dataset']!=d or row['method']!=source_method:continue
            key=(row['scene'],row['episode']);assert key in expected[d] and key not in records[d][m]
            ref=manifest['references'][d+'/'+key[0]+'/'+key[1]]
            valid=ref['initial'] is not None and ref['initial']>0
            assert bool(row[spl_key])==valid
            item=dict(dataset=d,method=m,scene=key[0],episode=key[1],category=ref['category'],
                      success=int(row[success_key]),spl=float(row[spl_key]) if valid else None)
            original_rows.append(item);records[d][m][key]=item
        assert set(records[d][m])==expected[d]
        st=stats(records[d][m].values());verified=original_audit['methods'][d][m]
        for k in ['n','success','sr_pct','spl_n','spl']:assert abs(st[k]-verified[k])<1e-10,(d,m,k,'cache/audit mismatch')
assert len(original_rows)==24101

# The qualitative controls must reproduce the eventual full results exactly.
for m in native:
    control=ROOT/'controls'/m/'mp3d/2azQ1b91cZZ/37.json.gz'
    a=json.loads(gzip.decompress(control.read_bytes()))
    b=json.loads(gzip.decompress(locate(m,'mp3d','2azQ1b91cZZ','37').read_bytes()))
    for k in ['actions','positions','success','spl','final_pose','sensor_poses']:
        assert a[k]==b[k],('qualitative control/full mismatch',m,k)

checked={}
for spec in protocol['methods'].values():
    for filename,expected_hash in spec['file_sha256'].items():
        if filename not in checked:checked[filename]=hashlib.sha256(Path(filename).read_bytes()).hexdigest()
        assert checked[filename]==expected_hash,('source changed after freezing',filename)
for filename,digest in manifest['source_manifests'].items():
    assert hashlib.sha256(Path(filename).read_bytes()).hexdigest()==digest

summary=dict(status='complete',manifest_sha256=manifest_hash,new_executions=6886,
             motion_audit=dict(records_scanned=6886,flagged_records=len(motion_seen),status='passed',
                 audit_sha256=hashlib.sha256(motion_raw).hexdigest(),explanation=motion['explanation']),
             methods={d:{m:stats(records[d][m].values()) for m in canonical_methods} for d in records},
             buildings={},paired_vs_dualstance={},termination={},
             original_data=dict(trajectory_audit_records=24101,trajectory_audit_sha256=hashlib.sha256(original_audit_raw).hexdigest(),
                 score_cache='arrival-transfer-ablation-v1/results/full-paired.csv',score_cache_sha256=cache_hash,
                 note='All original trajectories were audited separately this turn. Cached per-task scores reproduce every audited aggregate exactly.'),
             protocol_note='Released-weight transfers without fine-tuning. OVSegDT uses annotated-mesh target masks. ThreeDiff uses a NavMesh floor plan, repeated-start history, discrete waypoint execution and mesh-based STOP; no oracle goal-coordinate fallback. Original benchmark claims are not reproduced by these numbers.')
for d in records:
    summary['buildings'][d]={m:{s:stats(r for (scene,i),r in rs.items() if scene==s) for s in manifest['tasks'][d]} for m,rs in records[d].items()}
    summary['termination'][d]={m:dict(Counter(r['termination'] for r in records[d][m].values())) for m in native}
    summary['paired_vs_dualstance'][d]={}
    scenes=sorted(manifest['tasks'][d])
    for m in native:
        pairs=[(records[d]['dualstance'][key],records[d][m][key]) for key in sorted(expected[d])]
        blocks=[]
        for scene in scenes:
            ps=[(a,b) for a,b in pairs if a['scene']==scene]
            blocks.append([len(ps),sum(a['success']-b['success'] for a,b in ps),
                           sum(a['spl'] is not None for a,b in ps),sum(a['spl']-b['spl'] for a,b in ps if a['spl'] is not None)])
        blocks=np.asarray(blocks,dtype=float);rng=np.random.default_rng(20261201)
        sums=blocks[rng.integers(0,len(scenes),size=(10000,len(scenes)))].sum(axis=1)
        sr=100*sums[:,1]/sums[:,0];spl=sums[:,3]/sums[:,2]
        summary['paired_vs_dualstance'][d][m]=dict(both_success=sum(a['success'] and b['success'] for a,b in pairs),
            dualstance_only=sum(a['success'] and not b['success'] for a,b in pairs),baseline_only=sum(b['success'] and not a['success'] for a,b in pairs),
            both_failure=sum(not a['success'] and not b['success'] for a,b in pairs),
            delta_sr_pp=100*sum(a['success']-b['success'] for a,b in pairs)/len(pairs),
            delta_spl=statistics.mean(a['spl']-b['spl'] for a,b in pairs if a['spl'] is not None),
            delta_sr_pp_cluster95=np.quantile(sr,[.025,.975]).tolist(),delta_spl_cluster95=np.quantile(spl,[.025,.975]).tolist(),
            bootstrap=dict(unit='building',draws=10000,seed=20261201))
if (ROOT/'distributed-plan.json').exists():
    distributed=json.loads((ROOT/'distributed-plan.json').read_text())
    controls=json.loads((ROOT/'105-cross-host-control-audit.json').read_text())
    assert controls['status']=='passed' and controls['full_manifest_sha256']==manifest_hash
    assert controls['protocol_sha256']==hashlib.sha256((ROOT/'frozen-native-protocol.json').read_bytes()).hexdigest()
    for host in ['105','106']:
        host_status=json.loads((ROOT/('distributed-status-'+host+'.json')).read_text())
        assert host_status['status']=='complete' and not host_status['failures']
    summary['execution']=dict(hosts={'106':'NVIDIA RTX A6000','105':'NVIDIA GeForce RTX 4090'},
        completed_before_split=distributed['completed_before_split'],remaining_assignments=distributed['assigned_tasks'],
        cross_host_controls='The delegated OVSegDT control matched all 500 actions, positions, terminal camera poses and evaluator metrics exactly. ThreeDiff showed a control difference and remained entirely on 106.',
        cross_host_control_audit_sha256=hashlib.sha256((ROOT/'105-cross-host-control-audit.json').read_bytes()).hexdigest(),
        policy_change=False,seed_change=False,scoring_change=False)
out=ROOT/'comparison';out.mkdir(exist_ok=True)
(out/'full-results.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
def csvwrite(path,items):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
assert len(rows)==6886
csvwrite(out/'full-2026-episodes.csv',rows)
csvwrite(out/'full-original-episodes.csv',original_rows)
csvwrite(out/'full-summary.csv',[dict(dataset=d,method=m,**st) for d,ms in summary['methods'].items() for m,st in ms.items()])
public_protocol=dict(manifest_sha256=manifest_hash,datasets=protocol['datasets'],methods={},original_data=summary['original_data'])
public_protocol['motion_audit']=summary['motion_audit']
if 'execution' in summary:public_protocol['execution']=summary['execution']
for m,p in protocol['methods'].items():
    public_protocol['methods'][m]={k:p[k] for k in ['frozen_at_utc','source_commit','adaptations','changes_for_full_cohorts','inherits_135_task_protocol_sha256']}
    public_protocol['methods'][m].update(protocol_sha256=protocol_hashes[m],controls=p['controls'],
        file_sha256=[dict(filename=Path(filename).name,sha256=h) for filename,h in p['file_sha256'].items()])
(out/'full-protocol.json').write_text(json.dumps(public_protocol,indent=2)+'\n')
lines=['All original cohorts audited. No missing tasks.','dataset | method | successes/tasks | SR (%) | SPL']
for d,ms in summary['methods'].items():
    for m,st in ms.items():lines.append(f"{d} | {m} | {st['success']}/{st['n']} | {st['sr_pct']:.2f} | {st['spl']:.4f}")
lines+=['',summary['protocol_note']]
(out/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
with tarfile.open(ROOT/'full-results-2026-audited.tar.gz','w:gz') as archive:
    for folder in ['comparison','results','controls','cross-host-controls','motion-replays']:
        for p in sorted((ROOT/folder).rglob('*')):
            if p.is_file() and not p.name.endswith('.tmp'):archive.add(p,arcname=str(p.relative_to(ROOT)))
    for p in sorted(ROOT.glob('*.py')):archive.add(p,arcname=p.name)
    for p in sorted(ROOT.glob('*.sh')):archive.add(p,arcname=p.name)
    for name in ['frozen-native-protocol.json','full-manifest.json','execution-plan.json','campaign-status.json']:
        archive.add(ROOT/name,arcname=name)
    for name in ['execution-attempts.jsonl','execution-restart.json','original-cohorts-audit.json',
                 'distributed-plan.json','distributed-status-105.json','distributed-status-106.json',
                 '105-cross-host-control-audit.json','105-staging-audit.json','execution-host-105.jsonl','105-resource-adjustment.json',
                 'native-motion-flags.json','native-motion-replay-audit.json']:
        if (ROOT/name).exists():archive.add(ROOT/name,arcname=name)
digest=hashlib.sha256((ROOT/'full-results-2026-audited.tar.gz').read_bytes()).hexdigest()
(ROOT/'full-results-2026-audited.sha256').write_text(digest+'  full-results-2026-audited.tar.gz\n')
print('FULL_AUDITED_ARCHIVE_READY',digest,flush=True)

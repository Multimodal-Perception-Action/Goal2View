"""Independently derive every hybrid score and handoff from saved trajectories."""
import collections,csv,gzip,hashlib,io,json,math,statistics,tarfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
protocol_raw=(ROOT/'frozen-protocol.json').read_bytes();p=json.loads(protocol_raw)
protocol_hash=hashlib.sha256(protocol_raw).hexdigest()
rows=[];summaries=[];effects={};counts=collections.Counter()
def read(path):
    raw=path.read_bytes();return raw,json.loads(gzip.decompress(raw))
def stats(records):
    valid=[r['spl'] for r in records if r['spl'] is not None]
    return dict(episodes=len(records),hits=sum(r['success'] for r in records),sr=100*statistics.mean(r['success'] for r in records),spl_n=len(valid),spl=statistics.mean(valid))
for dataset,scenes in p['tasks'].items():
    effects[dataset]={}
    expected={(s,i) for s,ids in scenes.items() for i in ids}
    for method in p['methods']:
        observed={(f.parent.name,f.name[:-8]) for f in (ROOT/'results'/method/dataset).glob('*/*.json.gz')}
        assert observed==expected,(dataset,method,'missing',len(expected-observed),'extra',len(observed-expected))
        records=[];before=[];blocks=[]
        for scene,ids in scenes.items():
            pairs=[]
            for episode in ids:
                key='/'.join([method,dataset,scene,episode]);rel=Path(method)/dataset/scene/(episode+'.json.gz')
                payload,r=read(ROOT/'results'/rel);raw,b=read(ROOT/'independent-traces'/rel)
                assert hashlib.sha256(raw).hexdigest()==p['baseline_trace_sha256'][key]==r['baseline_trace_sha256']
                assert r['protocol_sha256']==protocol_hash and r['manifest_sha256']==p['manifest_sha256']
                assert (r['method'],r['dataset'],r['scene'],r['episode'])==(method,dataset,scene,episode)
                assert r['initial']==b['initial'] and r['category']==b['category']
                actions=r['actions'];positions=np.asarray(r['positions']);bp=np.asarray(b['positions'])
                assert 0<len(actions)<=500 and positions.shape==(len(actions)+1,3) and np.isfinite(positions).all()
                length=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
                assert abs(length-r['length_m'])<1e-5
                assert r['success']==int(actions[-1]==0 and r['final'] is not None and r['final']<.1)
                if r['initial'] is not None:assert abs(r['spl']-r['success']*r['initial']/max(r['initial'],length))<1e-4
                else:assert r['spl'] is None
                first=None
                for k,intent in enumerate(b['actions']):
                    # Simulator states and the frozen online rule are float32.
                    # Preserve that dtype at strict geometric thresholds.
                    trail=bp[max(0,k-47):k+1].astype(np.float32)
                    stalled=len(trail)==48 and np.linalg.norm(trail[-1]-trail[0])<.45 and np.linalg.norm(trail-trail[-1],axis=1).max()<1.
                    if intent==0 or stalled:
                        first=dict(step=k,reason='native_stop' if intent==0 else '48_step_stall',native_intent=intent);break
                handoff=r['handoff']
                if first is None:
                    assert handoff is None and actions==b['actions'] and np.max(np.linalg.norm(positions-bp,axis=1))<1e-5
                    assert r['success']==b['success'] and r['spl']==b['spl'];counts[method,dataset,'none']+=1
                else:
                    assert all(handoff[k]==v for k,v in first.items()),(key,'handoff mismatch')
                    k=first['step'];assert actions[:k]==b['actions'][:k]
                    assert np.max(np.linalg.norm(positions[:k+1]-bp[:k+1],axis=1))<1e-5
                    assert handoff['remaining_actions']==500-k and math.dist(handoff['position'],positions[k])<1e-5
                    assert r['prefix_max_position_error_m']<1e-5
                    counts[method,dataset,first['reason']]+=1
                row=dict(dataset=dataset,method=method,scene=scene,episode=episode,category=r['category'],
                         success=r['success'],spl=r['spl'],initial=r['initial'],final=r['final'],length_m=length,actions=len(actions),
                         handoff_step=handoff['step'] if handoff else None,handoff_reason=handoff['reason'] if handoff else None,
                         independent_success=b['success'],independent_spl=b['spl'],independent_length_m=b['length_m'],
                         trace_sha256=hashlib.sha256(payload).hexdigest(),baseline_trace_sha256=r['baseline_trace_sha256'])
                rows.append(row);records.append(r);before.append(b);pairs.append((r,b))
            blocks.append([len(pairs),sum(a['success']-b['success'] for a,b in pairs),
                          sum(a['spl'] is not None for a,b in pairs),sum(a['spl']-b['spl'] for a,b in pairs if a['spl'] is not None)])
        a,b=stats(records),stats(before)
        assert a['episodes']==(1248 if dataset=='hssd' else 2195) and a['spl_n']==(1217 if dataset=='hssd' else 2195)
        summaries.append(dict(dataset=dataset,method=method,**a,independent_sr=b['sr'],independent_spl=b['spl']))
        block=np.asarray(blocks,dtype=float);rng=np.random.default_rng(20261202)
        draws=block[rng.integers(0,len(block),size=(10000,len(block)))].sum(axis=1)
        pairs=list(zip(records,before));joint=[(x,y) for x,y in pairs if x['success'] and y['success']]
        effects[dataset][method+'_vs_independent']=dict(only_a=sum(x['success'] and not y['success'] for x,y in pairs),
            only_b=sum(y['success'] and not x['success'] for x,y in pairs),joint=len(joint),
            joint_mean_m=[statistics.mean(x['length_m'] for x,y in joint),statistics.mean(y['length_m'] for x,y in joint)] if joint else None,
            delta_sr_pp=a['sr']-b['sr'],delta_spl=a['spl']-b['spl'],
            sr95=np.quantile(100*draws[:,1]/draws[:,0],[.025,.975]).tolist(),
            spl95=np.quantile(draws[:,3]/draws[:,2],[.025,.975]).tolist())
        print('AUDITED',dataset,method,json.dumps(summaries[-1]),flush=True)
assert len(rows)==6886
for dataset,control in p['controls'].items():
    for method in p['methods']:
        for episode in control['ids']:
            rel=Path(method)/dataset/control['scene']/(episode+'.json.gz')
            _,a=read(ROOT/'controls'/rel);_,b=read(ROOT/'results'/rel)
            for field in ['actions','positions','success','spl','final_pose','sensor_poses','handoff']:
                assert a[field]==b[field],('control/full mismatch',method,dataset,field)
for path,digest in {**p['code_sha256'],**p['pool_sha256']}.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
out=ROOT/'comparison';out.mkdir(exist_ok=True)
def csvwrite(name,items):
    with (out/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(items[0]),lineterminator='\n');writer.writeheader();writer.writerows(items)
csvwrite('hybrid-episodes.csv',rows);csvwrite('hybrid-summary.csv',summaries)
(out/'hybrid-paired-effects.json').write_text(json.dumps(effects,indent=2)+'\n')
audit=dict(status='passed',records=6886,protocol_sha256=protocol_hash,
           handoff_arithmetic='Simulator float32; see handoff-precision-audit.json for the five float64 reconstruction boundary differences.',
           handoffs={'/'.join(k):v for k,v in sorted(counts.items())},summaries=summaries,
           bootstrap=dict(unit='building',draws=10000,seed=20261202),interpretation=p['interpretation'])
(out/'hybrid-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
with tarfile.open(ROOT/'fig5-hybrid-audited.tar.gz','w:gz') as tar:
    for folder in ['comparison','results','controls']:
        for path in sorted((ROOT/folder).rglob('*')):
            if path.is_file() and not path.name.endswith('.tmp'):tar.add(path,arcname=str(path.relative_to(ROOT)))
    for path in ROOT.glob('*.py'):tar.add(path,arcname=path.name)
    for name in ['frozen-protocol.json','campaign-status.json','control-status.json']:
        tar.add(ROOT/name,arcname=name)
digest=hashlib.sha256((ROOT/'fig5-hybrid-audited.tar.gz').read_bytes()).hexdigest()
(ROOT/'fig5-hybrid-audited.sha256').write_text(digest+'  fig5-hybrid-audited.tar.gz\n')
print('HYBRID_ARCHIVE_READY',digest,flush=True)

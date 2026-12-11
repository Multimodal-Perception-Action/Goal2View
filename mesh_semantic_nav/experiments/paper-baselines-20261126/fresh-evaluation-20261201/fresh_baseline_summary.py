import json,gzip,csv,math,statistics,itertools,hashlib,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'baselines'
M=json.loads((ROOT/'fresh-frozen.json').read_bytes());digest=hashlib.sha256((ROOT/'fresh-frozen.json').read_bytes()).hexdigest()
METHODS=['dualstance','mapg','partnr','mt_eqa','ok_robot','hovsg','bim','habitat_snap']
expected={(s,i) for s,ids in M['tasks'].items() for i in ids}
records={};rows=[];missing={};hashes={}
for method in METHODS:
 records[method]={}
 for scene,ep in sorted(expected):
  p=(ROOT/'runs' if method=='dualstance' else OUT/'episodes'/method)/scene/(ep+'.json.gz')
  if not p.exists():missing.setdefault(method,[]).append(scene+'/'+ep);continue
  r=json.loads(gzip.decompress(p.read_bytes()))
  assert (r['scene'],r['episode'])==(scene,ep) and r['manifest_sha256']==digest
  actions=r['actions'];assert 1<=len(actions)<=500 and len(r['positions'])==len(actions)+1
  length=sum(math.dist(a,b) for a,b in zip(r['positions'],r['positions'][1:]))
  assert abs(length-r.get('length',r.get('length_m')))<1e-5
  assert r['success']==int(actions[-1] in (0,'stop') and r['final'] is not None and r['final']<.1)
  if r['spl'] is not None:assert abs(r['spl']-r['success']*r['initial']/max(r['initial'],length))<1e-4
  if method!='dualstance':
   ref=records['dualstance'][scene,ep]
   assert r['category']==ref['category'] and math.dist(r['positions'][0],ref['positions'][0])<1e-5 and abs(r['initial']-ref['initial'])<1e-5
  for file,h in r.get('source_hashes',{}).items():
   if file in hashes:assert hashes[file]==h
   else:
    assert hashlib.sha256((OUT/'source'/file).read_bytes()).hexdigest()==h
    hashes[file]=h
  records[method][scene,ep]=r
  rows.append(dict(method=method,scene=scene,episode=ep,category=r['category'],success=r['success'],spl=r['spl'],initial=r['initial'],final=r['final'],length=length,actions=len(actions),reason=r['reason']))
def stats(rs):
 rs=list(rs);valid=[r['spl'] for r in rs if r['spl'] is not None]
 return dict(n=len(rs),success=sum(r['success'] for r in rs),sr_pct=100*statistics.mean(r['success'] for r in rs) if rs else None,spl_n=len(valid),spl=statistics.mean(valid) if valid else None)
result=dict(status='partial' if missing else 'complete',manifest_sha256=digest,missing={m:len(v) for m,v in missing.items()},methods={m:stats(rs.values()) for m,rs in records.items()},buildings={m:{s:stats(r for (sc,i),r in rs.items() if sc==s) for s in M['selected']} for m,rs in records.items()},scope=M['scope'],protocol='Independent adaptations exactly as paper primary tables, including original per-method arrival and abort rules. No tuning on this cohort.')
if not missing:
 result['paired_vs_dualstance']={}
 for m in METHODS[1:]:
  pairs=[(records['dualstance'][k],records[m][k]) for k in sorted(expected)]
  item=dict(ours_only=sum(a['success'] and not b['success'] for a,b in pairs),baseline_only=sum(b['success'] and not a['success'] for a,b in pairs),both=sum(a['success'] and b['success'] for a,b in pairs),delta_sr_pp=result['methods']['dualstance']['sr_pct']-result['methods'][m]['sr_pct'],delta_spl=result['methods']['dualstance']['spl']-result['methods'][m]['spl'])
  blocks=[[(a,b) for (s,i),a in records['dualstance'].items() if s==scene for b in [records[m][s,i]]] for scene in M['selected']]
  vals=[]
  for draw in itertools.product(range(5),repeat=5):
   pairs2=[p for j in draw for p in blocks[j]]
   vals.append((100*statistics.mean(a['success']-b['success'] for a,b in pairs2),statistics.mean(a['spl']-b['spl'] for a,b in pairs2)))
  for col,name in enumerate(['delta_sr_pp_cluster95','delta_spl_cluster95']):
   v=sorted(t[col] for t in vals);item[name]=[v[int(.025*len(v))],v[int(.975*len(v))]]
  result['paired_vs_dualstance'][m]=item
 result['interval_note']='Descriptive exact 5^5 building bootstrap, only five buildings; not a strong population significance claim.'
(OUT/'comparison.json').write_text(json.dumps(result,indent=2))
with (OUT/'comparison-episodes.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with (OUT/'comparison-summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['method','n','success','sr_pct','spl_n','spl']);w.writeheader();w.writerows(dict(method=m,**s) for m,s in result['methods'].items())
print(json.dumps({k:result[k] for k in ['status','missing','methods']},indent=2))
if not missing:
 lines=['Same 5 HSSD project-held-out buildings, 135 episodes; independent paper baselines.','method | success/tasks | SR (%) | SPL']
 for m,s in result['methods'].items():lines.append(f"{m} | {s['success']}/{s['n']} | {s['sr_pct']:.2f} | {s['spl']:.4f}")
 lines.extend(['',result['scope'],result['protocol'],result['interval_note']])
 (OUT/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
 with tarfile.open(ROOT/'fresh-baseline-comparison.tar.gz','w:gz') as t:
  for p in OUT.rglob('*'):
   if p.is_file() and (p.suffix in ('.py','.csv','.log','.txt') or p.name.endswith('.json') or p.name.endswith('.json.gz')) and not any(x in p.parts for x in ['expert-cache','station-cache']):t.add(p,arcname=str(p.relative_to(ROOT)))
  for p in ROOT.glob('fresh_baseline*.py'):t.add(p,arcname=p.name)
  for name in ['fresh-frozen.json','method-sha256.json','control-replay-passed.json','fresh-results.json']:t.add(ROOT/name,arcname=name)
  for p in (ROOT/'runs').glob('*/*.json.gz'):t.add(p,arcname=str(p.relative_to(ROOT)))
 print('PACKAGED',ROOT/'fresh-baseline-comparison.tar.gz')

import pathlib,gzip,json,csv,collections,math,statistics,tarfile
E=pathlib.Path('/amax/shared/DualStance-paper-review/experiments/paper-baselines-20261126')
out=pathlib.Path('/amax/zejian/dualstance-review-20261201')
rows=list(csv.DictReader((E/'arrival-transfer-ablation-v1/results/full-paired.csv').open()))
report={}
for ds in ['hssd','mp3d']:
 rr=[r for r in rows if r['dataset']==ds and r['method']=='full_reference']
 paths=list((E/'final-stop-height-v1/runs/no_stop_check'/ds).glob('*/*.json.gz'))
 rec=[json.loads(gzip.decompress(p.read_bytes())) for p in paths]
 index={r['key']:r for r in rec}
 assert len(index)==len(rec)==len(rr)
 for r in rr:
  a=index[r['scene']+'/'+r['episode']]
  assert int(r['success'])==a['success']
  assert (r['spl']=='')==(a['spl'] is None)
  if a['spl'] is not None: assert abs(float(r['spl'])-a['spl'])<1e-9
  assert abs(float(r['length_m'])-a['length'])<1e-8
 bad=[]
 for a in rec:
  assert len(a['positions'])==len(a['actions'])+1
  length=sum(math.dist(p,q) for p,q in zip(a['positions'],a['positions'][1:]))
  assert abs(length-a['length'])<1e-7
  assert a['success']==int(a['actions'][-1]=='stop' and a['final'] is not None and a['final']<.1)
  if a['spl'] is not None: assert abs(a['spl']-a['success']*a['initial']/max(a['initial'],length))<1e-4
 report[ds]={'n':len(rec),'hits':sum(a['success'] for a in rec),'spl_n':sum(a['spl'] is not None for a in rec),'spl':statistics.mean(a['spl'] for a in rec if a['spl'] is not None),'scenes':len(set(a['key'].split('/')[0] for a in rec)),'low_gate_episodes':sum(a['below_gate']>0 for a in rec),'reasons':dict(collections.Counter(a['reason'] for a in rec)),'events':dict(collections.Counter(e['kind'] for a in rec for e in a['events']))}
 sample=index.get('2azQ1b91cZZ/37')
 if sample: report[ds]['episode37']={k:v for k,v in sample.items() if k not in ['positions','actions']}
(out/'audit-recomputed.json').write_text(json.dumps(report,indent=2))
with tarfile.open(out/'review-evidence.tar.gz','w:gz') as tar:
 for p in E.rglob('*.py'): tar.add(p,arcname=str(p.relative_to(E)))
 for rel in ['arrival-transfer-ablation-v1/results/full-paired.csv','arrival-transfer-ablation-v1/results/full-summary.csv','arrival-transfer-ablation-v1/results/full-paired-effects.json','independent-mapg-bim-hov-v1/results/all-independent.csv','external-full-dual-transfer-v1/results/full-paired.csv']:
  p=E/rel
  if p.exists():tar.add(p,arcname=rel)
 tar.add(out/'audit-recomputed.json',arcname='audit-recomputed.json')
print(json.dumps(report,indent=2))

import pathlib,csv,json,collections,statistics,tarfile,importlib.util
E=pathlib.Path('/amax/shared/DualStance-paper-review/experiments/paper-baselines-20261126'); out=pathlib.Path('/amax/zejian/dualstance-review-20261201')
rows=list(csv.DictReader((E/'arrival-transfer-ablation-v1/results/full-paired.csv').open()))
sums=list(csv.DictReader((E/'arrival-transfer-ablation-v1/results/full-summary.csv').open()))
for s in sums:
 r=[r for r in rows if (r['dataset'],r['method'])==(s['dataset'],s['method'])]
 assert len(r)==len(set((x['scene'],x['episode']) for x in r))==int(s['episodes'])
 assert sum(int(x['success']) for x in r)==int(s['hits'])
 assert abs(statistics.mean(float(x['spl']) for x in r if x['spl'])-float(s['spl']))<1e-12
print('Verified 24 summary rows from',len(rows),'unique method-task rows')
spec=importlib.util.spec_from_file_location('pr',E/'arrival-transfer-ablation-v1/paired_report.py'); pr=importlib.util.module_from_spec(spec);spec.loader.exec_module(pr)
effects={}
for ds in ['hssd','mp3d']:
 g={}
 for m in ['full_reference','recovery','height_only','neither','views']:
  g[m]={(r['scene'],r['episode']):(int(r['success']),float(r['spl']) if r['spl'] else None,float(r['length_m'])) for r in rows if r['dataset']==ds and r['method']==m}
 effects[ds]={m:pr.dist(g['full_reference'],g[m],True) for m in ['recovery','height_only','neither','views']}
(out/'ablation-recomputed.json').write_text(json.dumps(effects,indent=2))
with tarfile.open(out/'review-evidence.tar.gz','w:gz',dereference=True) as tar:
 for p in E.rglob('*.py'):
  if p.exists():tar.add(p,arcname=str(p.relative_to(E)))
 for rel in ['arrival-transfer-ablation-v1/results/full-paired.csv','arrival-transfer-ablation-v1/results/full-summary.csv','arrival-transfer-ablation-v1/results/full-paired-effects.json','independent-mapg-bim-hov-v1/results/all-independent.csv','external-full-dual-transfer-v1/results/full-paired.csv']:
  p=E/rel
  if p.exists():tar.add(p,arcname=rel)
 for name in ['audit-recomputed.json','ablation-recomputed.json']:tar.add(out/name,arcname=name)
print(json.dumps(effects,indent=2))

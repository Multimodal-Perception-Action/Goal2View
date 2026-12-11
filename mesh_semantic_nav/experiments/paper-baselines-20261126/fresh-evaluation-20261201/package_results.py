import json,tarfile,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
d=json.loads((ROOT/'fresh-results.json').read_text())
assert d['status']=='complete' and not d['missing'] and d['all']['n']==135
lines=['DualStance frozen-method evaluation on project-held-out HSSD buildings','', 'All scenes and tasks selected before observing new results. See fresh-frozen.json for audit scope and exclusions.','Method: current no_stop_check; no parameter tuning; official training-split episodes used as project-held-out tasks.','', 'scene | successes/tasks | SR (%) | SPL | valid SPL tasks']
for s,r in d['buildings'].items():lines.append(f"{s} | {r['success']}/{r['n']} | {r['sr_pct']:.2f} | {r['spl']:.4f} | {r['spl_n']}")
r=d['all'];lines.append(f"TOTAL | {r['success']}/{r['n']} | {r['sr_pct']:.2f} | {r['spl']:.4f} | {r['spl_n']}")
lines+=['', 'SR building-bootstrap interval: '+str(d['sr_pct_building_bootstrap95']),'SPL building-bootstrap interval: '+str(d['spl_building_bootstrap95']),'', 'Intervals are descriptive: only five buildings; all 5^5 resamples enumerated.','No baseline was rerun on this cohort, so these results alone do not establish superiority.','Unexposed status means no prior usage found in the declared server audit scope, not proof of no undocumented human exposure.','', 'Manifest SHA256: '+d['manifest_sha256']]
(ROOT/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
chosen=['fresh-results.json','fresh-episodes.csv','fresh-frozen.json','method-sha256.json','control-replay-passed.json','inventory.log','control.log','RESULTS.txt','assembly-pointers.json']
files=[ROOT/n for n in chosen]+list(ROOT.glob('fresh_*.py'))+list((ROOT/'frozen-method').glob('*.py'))+list((ROOT/'runs').glob('*/*.json.gz'))+list((ROOT/'assets').glob('*/ready.json'))+list(ROOT.glob('run-*.log'))
with tarfile.open(ROOT/'fresh-evaluation-results.tar.gz','w:gz') as t:
 for p in files:t.add(p,arcname=str(p.relative_to(ROOT)))
print('\n'.join(lines));print('ARCHIVE_BYTES',(ROOT/'fresh-evaluation-results.tar.gz').stat().st_size)

"""Recompute four conditional contrasts and their interaction, paired by building."""
import csv
import json
from pathlib import Path
import numpy as np

out = Path(__file__).resolve().parent / 'results'
rows = list(csv.DictReader((out/'full-paired.csv').open(encoding='utf-8-sig')))
summary = json.loads((out/'full.json').read_text())
contrasts = {
    'selection_without_recovery': [('views',1),('neither',-1)],
    'selection_with_recovery': [('both',1),('recovery',-1)],
    'recovery_without_selection': [('recovery',1),('neither',-1)],
    'recovery_with_selection': [('both',1),('views',-1)],
    'interaction': [('both',1),('recovery',-1),('views',-1),('neither',1)]}
result = []
for ds, arms in summary.items():
    indexed = {}
    for r in rows:
        if r['dataset'] == ds:
            indexed.setdefault(r['key'], {})[r['arm']] = r
    for name, terms in contrasts.items():
        scenes = {}
        rescued = lost = 0
        for key, paired in indexed.items():
            assert paired.keys() == arms.keys()
            g = scenes.setdefault(key.split('/')[0], np.zeros(4))
            sr = sum(w*int(paired[a]['success']) for a,w in terms)
            g[0] += sr
            g[1] += 1
            valid = [bool(paired[a]['spl']) for a in arms]
            assert len(set(valid)) == 1
            if valid[0]:
                g[2] += sum(w*float(paired[a]['spl']) for a,w in terms)
                g[3] += 1
            rescued += sr == 1
            lost += sr == -1
        arr = np.array([scenes[s] for s in sorted(scenes)])
        assert len(arr)=={'hssd':42,'mp3d':11}[ds]
        assert arr[:,1].sum()==len(indexed) and arr[:,3].sum()==arms['both']['n_spl']
        rng = np.random.default_rng(20261129)
        bs = arr[rng.integers(len(arr),size=(10000,len(arr)))].sum(axis=1)
        def limits(a,b,scale=1):
            return (np.quantile(scale*bs[:,a]/bs[:,b],[.025,.975])).tolist()
        sr_pp=100*arr[:,0].sum()/arr[:,1].sum()
        spl_diff=arr[:,2].sum()/arr[:,3].sum()
        assert abs(sr_pp-sum(w*arms[a]['sr'] for a,w in terms))<1e-8
        assert abs(spl_diff-sum(w*arms[a]['spl'] for a,w in terms))<1e-8
        result.append(dict(dataset=ds,contrast=name,net_hits=int(arr[:,0].sum()),
            rescued=int(rescued) if len(terms)==2 else None,lost=int(lost) if len(terms)==2 else None,
            sr_pp=sr_pp,sr_ci=limits(0,1,100),spl_delta=spl_diff,spl_ci=limits(2,3)))
(out/'contrasts.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
for row in result:
    print(row['dataset'],row['contrast'],row['net_hits'],round(row['sr_pp'],3),
          round(row['spl_delta'],5),row['rescued'],row['lost'])
